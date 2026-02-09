import torch
from transformers import LayoutLMv3Processor, LayoutLMv3ForSequenceClassification
from PIL import Image

# 1. Setup paths and device
# Update 'models/checkpoints/checkpoint-XXXX' to your actual folder name
model_path = "./models/checkpoints\checkpoint-50" 
# image_path = r"C:\Users\sumit\OneDrive\Pictures\elden-ring-3840x2160-20375.jpg"
image_path = r"C:\Users\sumit\OneDrive\Pictures\Screenshots 1\Screenshot 2025-12-02 002541.png"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. Load the trained processor and model
# Processor handles the Tesseract OCR and Image patching automatically
processor = LayoutLMv3Processor.from_pretrained(model_path)
model = LayoutLMv3ForSequenceClassification.from_pretrained(model_path).to(device)
model.eval()

def classify_document(img_path):
    # Open and convert image to RGB
    image = Image.open(img_path).convert("RGB")
    
    # Preprocess: OCR -> Tokenize -> Patchify
    # apply_ocr=True ensures Tesseract runs on the image
    inputs = processor(image, return_tensors="pt", truncation=True)
    
    # Move inputs to same device as model
    for k, v in inputs.items():
        inputs[k] = v.to(device)

    # Perform inference
    with torch.no_grad():
        outputs = model(**inputs)
        
    # Get the predicted class index
    logits = outputs.logits
    predicted_class_idx = logits.argmax(-1).item()
    
    # Map index to class name
    class_name = model.config.id2label[predicted_class_idx]
    confidence = torch.softmax(logits, dim=-1).max().item()

    return class_name, confidence

# 3. Run prediction
if __name__ == "__main__":
    label, score = classify_document(image_path)
    print(f"--- Prediction Result ---")
    print(f"Document Type: {label}")
    print(f"Confidence:    {score:.2%}")