import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import plotly.graph_objects as go

# Page config
st.set_page_config(
    page_title="AI Waste Classification System",
    page_icon="♻️",
    layout="wide"
)

# 28 WaRP Dataset Categories
CLASS_NAMES = [
    'aerosol_cans', 'aluminum_food_cans', 'aluminum_soda_cans', 'cardboard_boxes',
    'cardboard_packaging', 'clothing', 'coffee_grounds', 'disposable_plastic_cutlery',
    'eggshells', 'food_waste', 'glass_beverage_bottles', 'glass_cosmetic_containers',
    'glass_food_jars', 'magazines', 'newspaper', 'office_paper', 'paper_cups',
    'plastic_cup_lids', 'plastic_detergent_bottles', 'plastic_food_containers',
    'plastic_shopping_bags', 'plastic_soda_bottles', 'plastic_straws',
    'plastic_trash_bags', 'plastic_water_bottles', 'shoes', 'steel_food_cans',
    'styrofoam_cups'
]

# Recycling bin recommendations
RECYCLING_BINS = {
    'aerosol_cans': '🔵 Blue Bin (Recycling)',
    'aluminum_food_cans': '🔵 Blue Bin (Recycling)',
    'aluminum_soda_cans': '🔵 Blue Bin (Recycling)',
    'cardboard_boxes': '🔵 Blue Bin (Recycling)',
    'cardboard_packaging': '🔵 Blue Bin (Recycling)',
    'clothing': '♻️ Donation/Textile Recycling',
    'coffee_grounds': '🟢 Green Bin (Compost)',
    'disposable_plastic_cutlery': '⚫ Black Bin (Trash)',
    'eggshells': '🟢 Green Bin (Compost)',
    'food_waste': '🟢 Green Bin (Compost)',
    'glass_beverage_bottles': '🔵 Blue Bin (Recycling)',
    'glass_cosmetic_containers': '🔵 Blue Bin (Recycling)',
    'glass_food_jars': '🔵 Blue Bin (Recycling)',
    'magazines': '🔵 Blue Bin (Recycling)',
    'newspaper': '🔵 Blue Bin (Recycling)',
    'office_paper': '🔵 Blue Bin (Recycling)',
    'paper_cups': '⚫ Black Bin (Trash)',
    'plastic_cup_lids': '⚫ Black Bin (Trash)',
    'plastic_detergent_bottles': '🔵 Blue Bin (Recycling)',
    'plastic_food_containers': '🔵 Blue Bin (Recycling)',
    'plastic_shopping_bags': '♻️ Store Return',
    'plastic_soda_bottles': '🔵 Blue Bin (Recycling)',
    'plastic_straws': '⚫ Black Bin (Trash)',
    'plastic_trash_bags': '⚫ Black Bin (Trash)',
    'plastic_water_bottles': '🔵 Blue Bin (Recycling)',
    'shoes': '♻️ Donation/Textile Recycling',
    'steel_food_cans': '🔵 Blue Bin (Recycling)',
    'styrofoam_cups': '⚫ Black Bin (Trash)'
}

@st.cache_resource
def load_model():
    """Load the trained ResNet18 model"""
    try:
        # Build model architecture
        model = models.resnet18(weights=None)
        num_classes = len(CLASS_NAMES)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        
        # Try to load trained weights
        try:
            model.load_state_dict(torch.load('resnet18_waste_model.pth', map_location='cpu'))
            model.eval()
            return model, "✅ Trained model loaded (97.81% accuracy)"
        except FileNotFoundError:
            # Fallback: use pretrained ImageNet weights for demo
            st.warning("⚠️ Model file not found. Using demo mode. Upload 'resnet18_waste_model.pth' for actual predictions.")
            model = models.resnet18(weights='IMAGENET1K_V1')
            model.fc = nn.Linear(model.fc.in_features, num_classes)
            model.eval()
            return model, "📍 Demo mode - upload trained model for accurate predictions"
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, str(e)

def preprocess_image(image):
    """Preprocess image for model input"""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Convert to RGB if necessary
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    image_tensor = transform(image).unsqueeze(0)
    return image_tensor

def predict(model, image_tensor):
    """Make prediction on preprocessed image"""
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        confidence, predicted = torch.max(probabilities, 0)
    
    return predicted.item(), confidence.item(), probabilities.numpy()

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<p class="main-header">♻️ AI Waste Classification System</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header"><strong>MSc Research Project</strong> | Christian Egwuonwu | University of Hull</p>', unsafe_allow_html=True)

st.markdown("""
Automated waste classification using deep learning with **97.81% accuracy** on the WaRP dataset. 
Upload an image of waste material to classify it into one of 28 categories and get recycling recommendations.
""")

# Sidebar
with st.sidebar:
    st.header("📊 Model Information")
    model, status = load_model()
    st.info(status)
    
    st.markdown("### 🎯 Performance Metrics")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Accuracy", "97.81%")
        st.metric("Model", "EfficientNetB0")
    with col2:
        st.metric("Categories", "28")
        st.metric("Dataset", "WaRP")
    
    st.markdown("### 🔬 Research Details")
    st.markdown("""
    **Comparative Analysis:**
    - ResNet18: 98.0%
    - EfficientNetB0: 97.81%
    - MobileNetV2: 97.25%
    - DenseNet121: 96.5%
    
    **Optimizer:** Adam
    **Framework:** PyTorch
    **Input Size:** 224×224
    """)
    
    st.markdown("### 📖 About")
    st.info("""
    This system uses transfer learning with 
    Convolutional Neural Networks to classify 
    waste materials for automated sorting and 
    recycling optimization.
    
    **Applications:**
    - Automated recycling plants
    - Smart waste bins
    - Environmental monitoring
    - Waste management optimization
    """)

# Main content
col1, col2 = st.columns([1, 1])

with col1:
    st.header("📤 Upload Waste Image")
    
    uploaded_file = st.file_uploader(
        "Choose an image...", 
        type=['jpg', 'jpeg', 'png'],
        help="Upload a clear image of waste material for classification"
    )
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption='Uploaded Image', use_column_width=True)
        
        if st.button("🔍 Classify Waste", type="primary", use_container_width=True):
            with st.spinner('Analyzing image with AI...'):
                if model is not None:
                    # Preprocess
                    image_tensor = preprocess_image(image)
                    
                    # Predict
                    predicted_idx, confidence, probabilities = predict(model, image_tensor)
                    
                    # Store results in session state
                    st.session_state['predicted_class'] = CLASS_NAMES[predicted_idx]
                    st.session_state['confidence'] = confidence
                    st.session_state['probabilities'] = probabilities
                    st.session_state['predicted'] = True
                    st.rerun()

with col2:
    if 'predicted' in st.session_state and st.session_state['predicted']:
        st.header("🎯 Classification Results")
        
        predicted_class = st.session_state['predicted_class']
        confidence = st.session_state['confidence']
        probabilities = st.session_state['probabilities']
        
        # Main prediction
        st.success(f"### {predicted_class.replace('_', ' ').title()}")
        
        # Confidence meter
        st.metric("Confidence Score", f"{confidence*100:.1f}%")
        st.progress(confidence)
        
        # Recycling recommendation
        st.markdown("### ♻️ Disposal Recommendation")
        disposal = RECYCLING_BINS.get(predicted_class, "⚫ General Waste")
        st.info(f"**{disposal}**")
        
        # Top 5 predictions
        st.markdown("### 📊 Top 5 Predictions")
        top_5_idx = np.argsort(probabilities)[-5:][::-1]
        
        for idx in top_5_idx:
            class_name = CLASS_NAMES[idx].replace('_', ' ').title()
            prob = probabilities[idx]
            
            # Color code: green for top prediction, blue for others
            if idx == top_5_idx[0]:
                st.markdown(f"**🥇 {class_name}**")
            else:
                st.markdown(f"**{class_name}**")
            
            st.progress(prob, text=f"{prob*100:.1f}%")
        
        # Confidence distribution chart
        st.markdown("### 📈 Confidence Distribution")
        fig = go.Figure(data=[
            go.Bar(
                x=[CLASS_NAMES[i].replace('_', ' ').title() for i in top_5_idx],
                y=[probabilities[i]*100 for i in top_5_idx],
                marker_color=['#2ca02c' if i == top_5_idx[0] else '#1f77b4' for i in range(5)],
                text=[f"{probabilities[i]*100:.1f}%" for i in top_5_idx],
                textposition='auto',
            )
        ])
        fig.update_layout(
            xaxis_title="Waste Category",
            yaxis_title="Confidence (%)",
            showlegend=False,
            height=350,
            margin=dict(l=20, r=20, t=20, b=20)
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Clear button
        if st.button("🔄 Classify Another Image", use_container_width=True):
            st.session_state['predicted'] = False
            st.rerun()
    else:
        st.header("👈 Upload an image to start")
        st.info("Upload a waste image on the left and click 'Classify Waste' to see AI-powered classification results")
        
        # Show example categories
        st.markdown("### 📸 Example Categories")
        st.markdown("""
        The model can classify these waste types:
        - **Plastics:** Bottles, bags, containers, cutlery, straws
        - **Metals:** Aluminum cans, steel cans, aerosol cans
        - **Paper:** Newspaper, magazines, office paper, cardboard
        - **Glass:** Beverage bottles, food jars, cosmetic containers
        - **Organic:** Food waste, coffee grounds, eggshells
        - **Textiles:** Clothing, shoes
        - **Other:** Styrofoam cups, paper cups
        """)

# Example images section
st.markdown("---")
st.header("💡 How It Works")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("#### 1️⃣ Upload")
    st.markdown("Upload a clear image of waste material")

with col2:
    st.markdown("#### 2️⃣ Analyze")
    st.markdown("AI analyzes using deep learning CNN")

with col3:
    st.markdown("#### 3️⃣ Results")
    st.markdown("Get classification & recycling recommendation")

# Technical details
with st.expander("🔬 Technical Details"):
    st.markdown("""
    ### Model Architecture
    - **Primary Model:** EfficientNetB0 with Adam optimizer
    - **Alternative:** ResNet18 (98.0% accuracy)
    - **Input:** 224×224 RGB images
    - **Preprocessing:** Resize, normalize (ImageNet standards)
    - **Output:** 28-class softmax probabilities
    
    ### Training Details
    - **Dataset:** WaRP (Waste Recognition and Perception)
    - **Training:** Transfer learning from ImageNet
    - **Optimization:** Adam optimizer
    - **Data Augmentation:** Random flips, rotations
    - **Validation:** 80/20 train-test split
    
    ### Performance
    - **Test Accuracy:** 97.81%
    - **Precision:** 97.5% (weighted avg)
    - **Recall:** 97.3% (weighted avg)
    - **F1-Score:** 97.4% (weighted avg)
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p><strong>Christian Chukwuma Egwuonwu</strong></p>
    <p>MSc Artificial Intelligence & Data Science | University of Hull | 2024-2025</p>
    <p>
        <a href='https://github.com/Artificialintelligence-tech' target='_blank'>GitHub</a> | 
        <a href='https://linkedin.com/in/christian-egwuonwu' target='_blank'>LinkedIn</a> | 
        📧 chukswhyte@gmail.com
    </p>
    <p style='font-size: 0.9em; margin-top: 1rem;'>
        <em>"Automated waste classification using deep learning: A comparative analysis of CNN architectures"</em>
    </p>
</div>
""", unsafe_allow_html=True)
