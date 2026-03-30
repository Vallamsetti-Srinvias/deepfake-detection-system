import os
import io
import base64

from flask import Flask, request, render_template, jsonify, url_for, session
from werkzeug.utils import secure_filename

# Imports for Image (TF/Keras)
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image

# Imports for Video (PyTorch)
import torch
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader
from torch.utils.data.dataset import Dataset
from torchvision import models
from torch.autograd import Variable
import cv2
import matplotlib.pyplot as plt
import face_recognition
from torch import nn

# === 1. FLASK APP INITIALIZATION & CONFIG ===
app = Flask(__name__)
app.secret_key = 'my_key'  # Required for session by video app
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max for images

# Ensure static folders exist for video processing
os.makedirs('static/video', exist_ok=True)
os.makedirs('static/images', exist_ok=True)


# === 2. IMAGE (TF/KERAS) MODEL SETUP ===
IMAGE_MODEL_PATH = 'models/deepfake.keras'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}

try:
    image_model = load_model(IMAGE_MODEL_PATH)
    print("✅ Image (Keras) Model loaded successfully")
except Exception as e:
    print(f"❌ Error loading image (Keras) model: {e}")
    image_model = None

def allowed_file(filename):
    """Checks if a filename has an allowed image extension"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def prepare_image_from_memory(img_file):
    """Prepare image for prediction directly from memory"""
    img = Image.open(img_file)
    if img.mode != 'RGB':
        img = img.convert('RGB')
    img = img.resize((224, 224))
    x = np.array(img) / 255.0
    return np.expand_dims(x, axis=0)

def image_to_base64(img_file):
    """Convert uploaded image to base64 for display without saving"""
    img_file.seek(0)
    img_data = img_file.read()
    img_base64 = base64.b64encode(img_data).decode('utf-8')
    img_file.seek(0)
    img = Image.open(img_file)
    format_lower = img.format.lower() if img.format else 'jpeg'
    return f"data:image/{format_lower};base64,{img_base64}"


# === 3. VIDEO (PYTORCH) MODEL SETUP ===

# Video Model Class Definition
class Model(nn.Module):
    def __init__(self, num_classes,latent_dim= 2048, lstm_layers=1 , hidden_dim = 2048, bidirectional = False):
        super(Model, self).__init__()
        # Note: 'pretrained=True' is deprecated. Using 'weights=...' is preferred in modern torchvision
        # but 'pretrained=True' will still work for now.
        model = models.resnext50_32x4d(pretrained = True) 
        self.model = nn.Sequential(*list(model.children())[:-2])
        self.lstm = nn.LSTM(latent_dim,hidden_dim, lstm_layers,  bidirectional)
        self.relu = nn.LeakyReLU()
        self.dp = nn.Dropout(0.4)
        self.linear1 = nn.Linear(2048,num_classes)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
    def forward(self, x):
        batch_size,seq_length, c, h, w = x.shape
        x = x.view(batch_size * seq_length, c, h, w)
        fmap = self.model(x)
        x = self.avgpool(fmap)
        x = x.view(batch_size,seq_length,2048)
        x_lstm,_ = self.lstm(x,None)
        return fmap,self.dp(self.linear1(x_lstm[:,-1,:]))

# Video Model Globals & Helpers
im_size = 112
mean=[0.485, 0.456, 0.406]
std=[0.229, 0.224, 0.225]

sm = nn.Softmax(dim=1) # Specify dimension for Softmax
inv_normalize =  transforms.Normalize(mean=-1*np.divide(mean,std),std=np.divide([1,1,1],std))

def im_convert(tensor):
    """ Display a tensor as an image. """
    image = tensor.to("cpu").clone().detach()
    image = image.squeeze()
    image = inv_normalize(image)
    image = image.numpy()
    image = image.transpose(1,2,0)
    image = image.clip(0, 1)
    return image

def predict(model,img,path = './'):
  fmap,logits = model(img.to('cpu'))
  params = list(model.parameters())
  weight_softmax = model.linear1.weight.detach().cpu().numpy()
  logits = sm(logits)
  _,prediction = torch.max(logits,1)
  confidence = logits[:,int(prediction.item())].item()*100
  print('confidence of prediction:',logits[:,int(prediction.item())].item()*100)
  return [int(prediction.item()),confidence]

class validation_dataset(Dataset):
    def __init__(self,video_names, sequence_length, transform = None):
        self.video_names = video_names
        self.transform = transform
        self.count = sequence_length
    def __len__(self):
        return len(self.video_names)
    def __getitem__(self,idx):
        video_path = self.video_names[idx]
        frames = []
        a = int(100/self.count) if self.count > 0 else 1
        first_frame = np.random.randint(0,a) if a > 0 else 0
        for i,frame in enumerate(self.frame_extract(video_path)):
            faces = face_recognition.face_locations(frame)
            try:
              top,right,bottom,left = faces[0]
              frame = frame[top:bottom,left:right,:]
            except:
              pass
            frames.append(self.transform(frame))
            if(len(frames) == self.count):
              break
        
        if len(frames) == 0:
            # Handle case where no frames were extracted (e.g., video empty or face not found)
            # Create a dummy tensor
            return torch.zeros(1, self.count, 3, im_size, im_size)
            
        frames = torch.stack(frames)
        # Pad if not enough frames
        if len(frames) < self.count:
            pad_size = self.count - len(frames)
            pad_tensor = torch.zeros(pad_size, 3, im_size, im_size)
            frames = torch.cat((frames, pad_tensor), dim=0)

        frames = frames[:self.count]
        return frames.unsqueeze(0)

    def frame_extract(self,path):
      vidObj = cv2.VideoCapture(path) 
      success = 1
      while success:
          success, image = vidObj.read()
          if success:
              yield image

# Load the Video Model Globally
VIDEO_MODEL_PATH = './models/model_90_acc_60_frames_final_data.pt'
video_device = torch.device('cpu')
try:
    video_model = Model(2).to(video_device)
    video_model.load_state_dict(torch.load(VIDEO_MODEL_PATH, video_device))
    video_model.eval()
    print("✅ Video (PyTorch) Model loaded successfully")
except Exception as e:
    print(f"❌ Error loading video (PyTorch) model: {e}")
    video_model = None


# === 4. FLASK ROUTES ===

# --- Routes from old app.py (Login Flow) ---

@app.route('/')
@app.route('/first')
def first():
    return render_template('first.html')

@app.route('/login')
def login():
    return render_template('login.html')

@app.route('/chart')
def chart():
    return render_template('chart.html')


# Page for VIDEO upload (linked from LandingPage.html)
@app.route('/video')
def video_upload_page():
    scrollValueText = 10  # Default value
    return render_template('uploader.html', scrollValueText=scrollValueText)

# Page for IMAGE upload (linked from LandingPage.html)
@app.route('/image')
def image_upload_page():
    return render_template('indeximage.html') # Use the image html

# Endpoint for VIDEO analysis
@app.route('/upload', methods=['POST'])
def upload_video():
    if video_model is None:
        return "Video model is not loaded. Please check server logs."

    fileReader = request.files['file']
    scroll_value = int(request.form['scrollValue'])
    
    # Save video file
    video_filename = secure_filename(fileReader.filename)
    video_filepath = os.path.join('static/video', video_filename)
    fileReader.save(video_filepath)
    
    path_to_videos= [video_filepath]
    print("Video path: ", path_to_videos[0])
    session['video_filename'] = video_filename
    
    train_transforms = transforms.Compose([
                                        transforms.ToPILImage(),
                                        transforms.Resize((im_size,im_size)),
                                        transforms.ToTensor(),
                                        transforms.Normalize(mean,std)])
    
    video_dataset = validation_dataset(path_to_videos, sequence_length = scroll_value, transform = train_transforms)

    # Use the globally loaded model
    model = video_model

    prediction_label = "Error"
    accuracy = 0.0

    try:
        for i in range(0,len(path_to_videos)):
            print(path_to_videos[i])
            prediction = predict(model, video_dataset[i],'./')
            accuracy = prediction[1]
            print("Confidence: ", accuracy)
            if prediction[0] == 1:
                prediction_label = "REAL"
            else:
                prediction_label = "FAKE"
    except Exception as e:
        print(f"Error during video prediction: {e}")
        prediction_label = "Prediction Error"
        accuracy = 0

    # --- Frame extraction and face detection ---
    cap = cv2.VideoCapture(path_to_videos[0])
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_interval = max(1, total_frames // int(scroll_value)) # Avoid division by zero
    
    frame_count = 0
    frame_index = 0
    frame_path = []
    face_index = 0
    face_path = []
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % frame_interval == 0:
            frame_filename = f'frame_{frame_index}.jpg'
            frame_output_path = os.path.join('static/images', frame_filename)
            frame_path.append(url_for('static', filename=f'images/{frame_filename}')) # Use url_for

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face_locations = face_recognition.face_locations(frame_rgb)

            for (top, right, bottom, left) in face_locations:
                face_image = frame[top:bottom, left:right]
                face_filename = f'face_{face_index}.jpg'
                face_output_path = os.path.join('static/images', face_filename)
                face_path.append(url_for('static', filename=f'images/{face_filename}')) # Use url_for
                
                cv2.imwrite(face_output_path, face_image)
                face_index += 1
                
                color = (0, 255, 0) if prediction_label == 'REAL' else (0, 0, 255)
                cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                
                label = f'{prediction_label}'
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 1.5
                text_size = cv2.getTextSize(label, font, font_scale, 1)[0]
                text_left = left + 5
                text_top = top - text_size[1] - 5
                cv2.rectangle(frame, (text_left - 5, text_top - 5), (text_left + text_size[0] + 5, text_top + text_size[1] + 5), color, cv2.FILLED)
                cv2.putText(frame, label, (text_left, text_top + text_size[1]), font, font_scale, (0, 0, 0), 1, cv2.LINE_AA)

            cv2.imwrite(frame_output_path, frame)
            frame_index += 1

        frame_count += 1

    cap.release()
    
    return render_template('results.html', prediction=prediction_label, accuracy=accuracy, frame_path=frame_path, face_path=face_path)


# Endpoint for IMAGE analysis
@app.route('/analyze', methods=['POST'])
def analyze_image():
    try:
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': 'No file provided'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'success': False, 'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'success': False, 'error': 'Invalid file type'}), 400
        
        if image_model is None:
            print("Image model not loaded")
            return jsonify({'success': False, 'error': 'Model not loaded'}), 500
        
        # Process image from memory
        file_copy = io.BytesIO(file.read())
        file.seek(0)  # Reset original file pointer
        
        x = prepare_image_from_memory(file)
        
        # Use the globally loaded model
        prediction = image_model.predict(x)[0][0]
        
        is_real = prediction > 0.5
        confidence = float(prediction if is_real else 1 - prediction)
        
        image_data_url = image_to_base64(file_copy)
        
        result = {
            'success': True,
            'label': 'Real' if is_real else 'Deepfake',
            'confidence': f"{confidence*100:.1f}%",
            'confidence_score': confidence,
            'image_url': image_data_url,
            'filename': secure_filename(file.filename)
        }
        
        print(f"Image Analysis complete: {result['label']} with {result['confidence']} confidence")
        return jsonify(result)
        
    except Exception as e:
        print(f"Error in analyze_image: {str(e)}")
        return jsonify({'success': False, 'error': f'Analysis failed: {str(e)}'}), 500


# === 5. RUN THE APP ===
if __name__ == "__main__":
    app.run(debug=True)