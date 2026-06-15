import os
import time
import tempfile
import logging
from typing import List

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from transformers import VideoMAEImageProcessor, VideoMAEForVideoClassification

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Initialize FastAPI App
app = FastAPI(
    title="Ego Activity Classifier",
    description="AI-powered backend project using VideoMAE to classify human activity from uploaded videos.",
    version="1.0.0",
)

# Global variables for model and processor
model_name = "MCG-NJU/videomae-base-finetuned-kinetics"
device = "cuda" if torch.cuda.is_available() else "cpu"
logger.info(f"Using device: {device}")

processor = None
model = None

@app.on_event("startup")
async def load_model():
    """
    Loads the Hugging Face VideoMAE model and image processor on application startup.
    This ensures that the model is loaded into memory only once, speeding up inference.
    """
    global processor, model
    logger.info(f"Loading model '{model_name}' onto {device}...")
    start_time = time.time()
    
    try:
        processor = VideoMAEImageProcessor.from_pretrained(model_name)
        model = VideoMAEForVideoClassification.from_pretrained(model_name)
        model.to(device)
        model.eval()
        
        load_time = time.time() - start_time
        logger.info(f"Model loaded successfully in {load_time:.2f} seconds.")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise RuntimeError("Model loading failed.") from e

def extract_frames(video_path: str, num_frames: int = 16) -> List[np.ndarray]:
    """
    Extracts evenly spaced frames from a video.
    
    Args:
        video_path: Path to the video file.
        num_frames: Number of frames to extract. VideoMAE standard is 16.
        
    Returns:
        A list of numpy arrays representing the frames in RGB format.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Could not open the video file.")
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < num_frames:
        # If video has fewer frames than required, we'll try to duplicate or space them
        logger.warning(f"Video has only {total_frames} frames, which is less than {num_frames}.")
    
    # Calculate the indices of frames to extract
    indices = np.linspace(0, max(0, total_frames - 1), num_frames, dtype=int)
    
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            # If reading fails, just append the last successfully read frame if possible
            if frames:
                frames.append(frames[-1])
            else:
                # Fallback to an empty frame (black)
                frames.append(np.zeros((224, 224, 3), dtype=np.uint8))
            continue
            
        # Resize frame to 224x224
        frame_resized = cv2.resize(frame, (224, 224))
        # Convert from BGR (OpenCV default) to RGB (expected by ImageProcessor)
        frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
        frames.append(frame_rgb)
        
    cap.release()
    return frames

@app.get("/")
async def health_check():
    """
    Health check endpoint.
    """
    return {"status": "ok", "message": "Ego Activity Classifier is running."}

@app.post("/predict", summary="Predict human activity from video")
async def predict_activity(video: UploadFile = File(...)):
    """
    Upload a video file to predict the activity being performed.
    
    Returns the top predicted activity label, its confidence score, and top-3 predictions.
    """
    if not video.filename:
        raise HTTPException(status_code=400, detail="No file provided")
    
    # Check for basic content types (video/*)
    if not video.content_type or not video.content_type.startswith("video/"):
        logger.warning(f"Received file with non-video content type: {video.content_type}")
        
    logger.info(f"Received video file: {video.filename}")
    start_time = time.time()
    
    # Save the uploaded file temporarily
    temp_file_path = None
    try:
        # Create a temporary file with the original extension
        suffix = os.path.splitext(video.filename)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            # Read in chunks to handle large files (e.g. 1MB at a time)
            while content := await video.read(1024 * 1024):
                temp_file.write(content)
            temp_file_path = temp_file.name
            
        logger.info(f"File saved temporarily at: {temp_file_path}")
        
        # 1. Frame Extraction
        extract_start = time.time()
        try:
            frames = extract_frames(temp_file_path, num_frames=16)
        except Exception as e:
            logger.error(f"Frame extraction failed: {e}")
            raise HTTPException(status_code=400, detail=f"Failed to process video file: {str(e)}")
            
        extract_time = time.time() - extract_start
        logger.info(f"Extracted {len(frames)} frames in {extract_time:.2f}s")
        
        # 2. Preprocessing & Inference
        inference_start = time.time()
        
        # Preprocess frames into tensors
        inputs = processor(list(frames), return_tensors="pt")
        # Move inputs to CPU or GPU based on availability
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            
            # Apply softmax to get probabilities
            probabilities = torch.nn.functional.softmax(logits, dim=-1)[0]
            
            # Get top 3 predictions
            top_k = 3
            top_probs, top_indices = torch.topk(probabilities, top_k)
            
            top_probs = top_probs.cpu().numpy()
            top_indices = top_indices.cpu().numpy()
            
            # Retrieve labels using the model's id2label mapping
            predictions = []
            for prob, idx in zip(top_probs, top_indices):
                label = model.config.id2label[idx]
                predictions.append({
                    "label": label,
                    "confidence": float(prob)
                })
        
        inference_time = time.time() - inference_start
        total_time = time.time() - start_time
        logger.info(f"Inference completed in {inference_time:.2f}s")
        
        # Formulate response
        top_prediction = predictions[0]
        logger.info(f"Predicted Activity: {top_prediction['label']} (Confidence: {top_prediction['confidence']:.2f})")
        
        response_data = {
            "activity": top_prediction["label"],
            "confidence": top_prediction["confidence"],
            "confidence_percentage": f"{top_prediction['confidence'] * 100:.1f}%",
            "top_3_predictions": predictions,
            "timings": {
                "extraction_time_sec": round(extract_time, 2),
                "inference_time_sec": round(inference_time, 2),
                "total_processing_time_sec": round(total_time, 2)
            }
        }
        
        return JSONResponse(content=response_data)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error during processing: {e}")
        raise HTTPException(status_code=500, detail="Internal server error during video processing.")
        
    finally:
        # 3. Clean up temporary file
        if temp_file_path and os.path.exists(temp_file_path):
            try:
                os.remove(temp_file_path)
                logger.info(f"Cleaned up temporary file: {temp_file_path}")
            except Exception as e:
                logger.error(f"Failed to delete temporary file {temp_file_path}: {e}")

if __name__ == "__main__":
    import uvicorn
    # Local development server
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
