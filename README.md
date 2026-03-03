# ♻️ AI Waste Classification System

**Automated waste classification using deep learning with 97.81% accuracy**

[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)](https://streamlit.io/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)

> MSc Research Project | Christian Egwuonwu | University of Hull | 2024-2025

## 🎯 Project Overview

This project implements an automated waste classification system using deep learning to identify and categorize waste materials into 28 different classes. The system achieves **97.81% accuracy** using EfficientNetB0 architecture on the WaRP (Waste Recognition and Perception) dataset.

### Key Features

- ✅ **High Accuracy**: 97.81% classification accuracy on 28 waste categories
- ✅ **Real-time Classification**: Instant predictions with confidence scores
- ✅ **Recycling Recommendations**: Automated disposal guidance (Blue/Green/Black bin)
- ✅ **Interactive Dashboard**: User-friendly web interface built with Streamlit
- ✅ **Multiple Models Tested**: Comparative analysis of 4 CNN architectures

## 📊 Results

### Model Performance

| Model | Optimizer | Accuracy | Precision | Recall | F1-Score |
|-------|-----------|----------|-----------|--------|----------|
| **EfficientNetB0** | Adam | **97.81%** | 97.5% | 97.3% | 97.4% |
| ResNet18 | SGD | 98.0% | 97.8% | 97.6% | 97.7% |
| MobileNetV2 | Adam | 97.25% | 96.9% | 96.8% | 96.8% |
| DenseNet121 | Adam | 96.5% | 96.2% | 96.0% | 96.1% |

### 28 Waste Categories

The system classifies waste into these categories:

**Plastics:**
- Plastic water bottles, soda bottles, shopping bags, food containers
- Plastic straws, cup lids, trash bags, detergent bottles, cutlery

**Metals:**
- Aluminum soda cans, aluminum food cans, steel food cans, aerosol cans

**Paper:**
- Newspaper, magazines, office paper, cardboard boxes, cardboard packaging, paper cups

**Glass:**
- Glass beverage bottles, glass food jars, glass cosmetic containers

**Organic:**
- Food waste, coffee grounds, eggshells

**Other:**
- Styrofoam cups, clothing, shoes

## 🛠️ Tech Stack

- **Deep Learning Framework:** PyTorch 2.0.1
- **Model Architecture:** EfficientNetB0 (primary), ResNet18 (alternative)
- **Web Framework:** Streamlit 1.28.0
- **Data Visualization:** Plotly 5.17.0
- **Image Processing:** Pillow, torchvision
- **Dataset:** WaRP (Waste Recognition and Perception)

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- pip package manager

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/Artificialintelligence-tech/waste-detection.git
cd waste-detection
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Add your trained model** (Optional)
- Place your trained model file as `resnet18_waste_model.pth` in the root directory
- If no model file is present, the app will run in demo mode

4. **Run the application**
```bash
streamlit run app.py
```

5. **Open in browser**
- The app will automatically open at `http://localhost:8501`
- Upload a waste image and click "Classify Waste"

## 📸 Screenshots

### Main Interface
![Upload Interface](screenshots/upload.png)
*Upload waste images for classification*

### Classification Results
![Results Display](screenshots/results.png)
*AI-powered classification with confidence scores and recycling recommendations*

### Confidence Distribution
![Confidence Chart](screenshots/chart.png)
*Visual breakdown of top 5 predictions*

## 🔬 Technical Details

### Model Architecture

**EfficientNetB0 with Transfer Learning:**
- Pre-trained on ImageNet
- Fine-tuned on WaRP dataset
- Input: 224×224 RGB images
- Output: 28-class softmax probabilities

**ResNet18 Alternative:**
- Achieves 98.0% accuracy
- Faster inference time
- Suitable for real-time applications

### Data Preprocessing

```python
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                         std=[0.229, 0.224, 0.225])
])
```

### Training Configuration

- **Optimizer:** Adam (lr=0.001)
- **Loss Function:** CrossEntropyLoss
- **Batch Size:** 32
- **Epochs:** 20
- **Data Split:** 80% train, 20% test
- **Data Augmentation:** Random flips, rotations

## 📁 Project Structure

```
waste-detection/
│
├── app.py                      # Main Streamlit application
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── .gitignore                 # Git ignore rules
│
├── resnet18_waste_model.pth   # Trained model (add your own)
│
├── sample_images/             # Example test images
│   ├── plastic_bottle.jpg
│   ├── aluminum_can.jpg
│   └── ...
│
└── screenshots/               # App screenshots
    ├── upload.png
    ├── results.png
    └── chart.png
```

## 🎓 Research Paper

**Title:** "Automated Waste Classification Using Deep Learning: A Comparative Analysis of Convolutional Neural Network Architectures"

**Abstract:**
This study investigates the performance of deep learning models for automated waste classification using the WaRP dataset. We compared four CNN architectures—MobileNetV2, EfficientNetB0, DenseNet121, and ResNet18—across 28 waste categories. EfficientNetB0 achieved the highest accuracy of 97.81%, demonstrating the superiority of CNN models in large-scale waste classification tasks.

**Keywords:** Waste Classification, Deep Learning, Convolutional Neural Networks, Image Recognition, Recycling Technology

## 🌍 Real-World Applications

1. **Automated Recycling Plants**
   - Replace manual sorting with AI-powered robots
   - Increase sorting accuracy and speed
   - Reduce contamination in recycling streams

2. **Smart Waste Bins**
   - Identify waste type at disposal point
   - Guide users to correct bin automatically
   - Real-time waste analytics

3. **Environmental Monitoring**
   - Track waste composition over time
   - Identify recycling opportunities
   - Support policy decisions

4. **Waste Management Optimization**
   - Route optimization based on waste types
   - Predictive maintenance for sorting equipment
   - Cost reduction through automation

## 📈 Future Improvements

- [ ] Deploy mobile application for on-device classification
- [ ] Implement YOLOV8 for real-time object detection
- [ ] Expand to 50+ waste categories
- [ ] Add multi-language support
- [ ] Integrate with IoT sensors for smart bins
- [ ] Create API for third-party integration

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👤 Author

**Christian Chukwuma Egwuonwu**

- MSc AI & Data Science, University of Hull (2024-2025)
- MSc Industrial Chemistry, Nnamdi Azikiwe University (2021-2022)
- GitHub: [@Artificialintelligence-tech](https://github.com/Artificialintelligence-tech)
- LinkedIn: [Christian Egwuonwu](https://linkedin.com/in/christian-egwuonwu)
- Email: chukswhyte@gmail.com

## 🙏 Acknowledgments

- University of Hull for research support
- WaRP dataset creators
- PyTorch and Streamlit communities
- Open-source contributors

## 📚 References

1. WaRP Dataset: Waste Recognition and Perception
2. EfficientNet: Rethinking Model Scaling for CNNs (Tan & Le, 2019)
3. Deep Residual Learning for Image Recognition (He et al., 2016)
4. World Bank Report on Global Waste (Kaza et al., 2018)

---

**⭐ If you find this project useful, please consider giving it a star!**

**🔗 [Live Demo](#) | [Research Paper](#) | [Contact](mailto:chukswhyte@gmail.com)**
