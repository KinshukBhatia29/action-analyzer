# Ego Activity Classifier

A complete AI-powered backend project that uses FastAPI and Hugging Face's VideoMAE to predict human activity from uploaded video files.

## Project Overview

This API allows a user to upload a video (`multipart/form-data`) and returns a JSON response containing the predicted activity label and the model's confidence score. It automatically handles video frame extraction, preprocessing, model inference, and temporary file cleanup.

## Features

- **FastAPI Backend**: Asynchronous and highly performant REST API.
- **VideoMAE Inference**: Utilizes a fine-tuned VideoMAE model for state-of-the-art video classification.
- **Automatic Frame Extraction**: Seamlessly extracts and processes exactly 16 evenly spaced frames from any uploaded video.
- **Auto GPU Support**: Will leverage CUDA if available, falling back to CPU gracefully.
- **Auto-Cleanup**: Safely handles and removes temporary files post-inference.

---

## 🚀 Setup & Installation

### 1. Clone or Download the Project
Make sure you are in the project root directory.

### 2. Create a Virtual Environment (Optional but Recommended)
```bash
python -m venv venv
source venv/bin/activate  # On macOS/Linux
# venv\Scripts\activate   # On Windows
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Local Development Server
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

---

## 📖 API Documentation & Usage

### Swagger UI
Once the server is running, FastAPI automatically generates interactive documentation. Visit:
- **Swagger UI**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **ReDoc**: [http://localhost:8000/redoc](http://localhost:8000/redoc)

### 1. Health Check (`GET /`)
Check if the server is up and running.
```bash
curl -X GET "http://localhost:8000/"
```

### 2. Predict Activity (`POST /predict`)

#### Expected Input:
- **Form Data Key**: `video`
- **Type**: File (e.g., `.mp4`, `.avi`)

#### Expected Output Example:
```json
{
  "activity": "running",
  "confidence": 0.94,
  "confidence_percentage": "94.0%",
  "top_3_predictions": [
    {"label": "running", "confidence": 0.94},
    {"label": "jogging", "confidence": 0.04},
    {"label": "walking", "confidence": 0.01}
  ],
  "timings": {
    "extraction_time_sec": 0.15,
    "inference_time_sec": 1.25,
    "total_processing_time_sec": 1.45
  }
}
```

#### cURL Example
```bash
curl -X POST "http://localhost:8000/predict" \
     -H "accept: application/json" \
     -H "Content-Type: multipart/form-data" \
     -F "video=@/path/to/your/test_video.mp4"
```

#### Postman Testing Steps
1. Open Postman and create a new **POST** request.
2. Enter the URL: `http://localhost:8000/predict`
3. Go to the **Body** tab.
4. Select **form-data**.
5. In the `Key` column, type `video` and change the type from `Text` to `File` by hovering over the right side of the key field.
6. In the `Value` column, upload your video file.
7. Click **Send** and view the JSON response at the bottom.

---

## 🧠 Educational Explanations

### What is VideoMAE?
VideoMAE (Video Masked Autoencoder) is a state-of-the-art vision transformer designed specifically for video understanding tasks. Standard image models look at 2D spatial information, but VideoMAE looks at 3D space-time information (the sequence of frames) to understand motion and action over time.

### Self-Supervised Learning (SSL)
Typically, models require millions of hand-labeled examples to learn (Supervised Learning). SSL allows a model to learn directly from raw, unlabeled data by solving a "pretext" task. For VideoMAE, it learns the underlying physics, movement, and structure of videos entirely on its own before we fine-tune it for specific tasks like activity classification.

### Masked Autoencoder (MAE)
An MAE takes an input, randomly "masks" (hides) a massive portion of it (up to 90% in VideoMAE), and forces the model to reconstruct the missing parts. By learning how to perfectly fill in the missing pieces of a video, the model inherently learns what human actions look like without ever needing a label.

### FastAPI Workflow
1. **Startup Event**: When the server boots up, FastAPI runs an `@app.on_event("startup")` hook to load the heavy AI model into memory/GPU just once.
2. **Request Routing**: When a POST request arrives at `/predict`, FastAPI parses the multi-part form data and provides a temporary file stream.
3. **Async Handling**: The request handler safely saves this to the local disk temporarily.
4. **Response**: Finally, FastAPI automatically serializes our Python dictionary into a JSON response.

### Frame Extraction Pipeline
Video models don't ingest the entire `.mp4` file directly. 
1. We use **OpenCV (`cv2.VideoCapture`)** to open the video.
2. We calculate the total number of frames and select exactly **16 evenly spaced frames**. (16 frames is the standard temporal window for VideoMAE).
3. We resize these frames to **224x224 pixels**.
4. We convert the color space from BGR (OpenCV's default) to RGB (what Hugging Face expects).

### Transformer Inference Flow
1. **Preprocessing**: The `VideoMAEImageProcessor` takes our 16 raw RGB frames, normalizes the pixel values, and packs them into a PyTorch tensor with a batch dimension: `(Batch, Channels, Time, Height, Width)`.
2. **Forward Pass**: The tensors are passed into the model under a `torch.no_grad()` context, ensuring we don't store gradients, saving memory and boosting speed.
3. **Logits**: The model outputs raw, un-normalized scores called "logits" for each of its known 400 Kinetics categories.
4. **Softmax**: We apply the `softmax` function to squish these logits into probabilities that sum to 1.0 (or 100%).
5. **Argmax / Top-K**: We identify the index with the highest probability, map that index to its human-readable string (like `"running"`), and return it to the user!
