import io
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import math
import os

app = FastAPI(
    title="Image Duplication Detection API",
    description="A simple API to detect if two images are duplicates using ResNet50.",
    version="1.0.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the pre-trained ResNet50 model
# We remove the final fully connected layer to get the feature vector
weights = models.ResNet50_Weights.DEFAULT
resnet = models.resnet50(weights=weights)
resnet.eval()

# Remove the classification head
modules = list(resnet.children())[:-1]
feature_extractor = nn.Sequential(*modules)

# Image transformations required by ResNet
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=weights.transforms().mean, 
        std=weights.transforms().std
    ),
])

def extract_features(image_bytes: bytes) -> torch.Tensor:
    """Extracts feature vector from an image using ResNet50."""
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    except Exception as e:
        raise ValueError("Invalid image file.")
    
    input_tensor = preprocess(image)
    input_batch = input_tensor.unsqueeze(0)  # create a mini-batch as expected by the model
    
    with torch.no_grad():
        features = feature_extractor(input_batch)
        
    return features.flatten()

def cosine_similarity(v1: torch.Tensor, v2: torch.Tensor) -> float:
    """Calculates the cosine similarity between two PyTorch tensors."""
    return torch.nn.functional.cosine_similarity(v1.unsqueeze(0), v2.unsqueeze(0)).item()

@app.post("/compare")
async def compare_images(
    image1: UploadFile = File(..., description="The first image file"),
    image2: UploadFile = File(..., description="The second image file"),
    threshold: float = 0.95
):
    """
    Compares two uploaded images and determines if they are duplicates.
    
    - **image1**: First image file (jpeg, png, etc.)
    - **image2**: Second image file (jpeg, png, etc.)
    - **threshold**: Similarity threshold (0.0 to 1.0) above which images are considered duplicates. Default is 0.95.
    """
    if not image1.content_type.startswith('image/') or not image2.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="Both files must be images.")

    try:
        # Read the files into memory
        bytes1 = await image1.read()
        bytes2 = await image2.read()
        
        # Extract features
        features1 = extract_features(bytes1)
        features2 = extract_features(bytes2)
        
        # Calculate similarity
        similarity = cosine_similarity(features1, features2)
        
        is_duplicate = bool(similarity >= threshold)
        
        return JSONResponse(content={
            "similarity_score": round(similarity, 4),
            "similarity_percentage": f"{round(similarity * 100, 2)}%",
            "is_duplicate": is_duplicate,
            "threshold": threshold
        })

    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred: {str(e)}")

@app.get("/")
def read_root():
    """Serve the HTML interface"""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    html_file = os.path.join(current_dir, "index.html")
    if os.path.exists(html_file):
        return FileResponse(html_file, media_type="text/html")
    return {"message": "Image Duplication Detection API is running. Send POST requests to /compare."}


