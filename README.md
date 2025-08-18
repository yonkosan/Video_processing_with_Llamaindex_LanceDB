# Video Processing with LlamaIndex and LanceDB

This project processes videos by extracting frames, audio, and text, then creates a multimodal index for intelligent querying. It uses free alternatives for LLM models and APIs.

## Features

- **Video Processing**: Download YouTube videos and extract frames at configurable FPS
- **Audio Extraction**: Extract audio from videos and transcribe to text
- **Multimodal Indexing**: Create searchable indices from video frames and transcribed text
- **Free LLM Integration**: Uses Ollama (local) and HuggingFace embeddings
- **Intelligent Querying**: Query the processed video content using natural language

## Prerequisites

- Python 3.8+
- FFmpeg (for video/audio processing)
- Ollama (for local LLM - optional)

## Installation

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd Video_processing_LlamaIndex_LanceDB
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Install FFmpeg:**
   - **Windows**: Download from [FFmpeg website](https://ffmpeg.org/download.html) or use chocolatey: `choco install ffmpeg`
   - **macOS**: `brew install ffmpeg`
   - **Ubuntu/Debian**: `sudo apt install ffmpeg`

5. **Install Ollama (Optional - for local LLM):**
   - Download from [Ollama website](https://ollama.ai/)
   - Install and run: `ollama run llama2`

## Usage

### Basic Usage

```python
from main import VideoProcessor

# Initialize processor
processor = VideoProcessor("./output")

# Process a video
video_url = "https://youtu.be/your-video-id"
query = "What is the main topic of this video?"

processor.process_video(video_url, query)
```

### Command Line Usage

```bash
python main.py
```

### Advanced Usage

```python
# Custom configuration
processor = VideoProcessor(
    output_base_path="./custom_output",
    frame_fps=0.5,  # Extract 1 frame every 2 seconds
    max_frames=30   # Maximum frames to extract
)

# Process without query
processor.process_video(video_url)

# Query existing index
index = processor.create_multimodal_index(frame_paths, text)
results = processor.query_index(index, "Your question here")
```

## Configuration

### Output Directory Structure

```
output/
├── video/           # Downloaded videos
├── mixed_data/      # Extracted frames and transcripts
│   ├── frames/      # Video frames
│   ├── audio.wav    # Extracted audio (temporary)
│   └── transcript.txt # Transcribed text
└── lancedb/         # Vector database files
```

### Environment Variables

Create a `.env` file for custom configurations:

```env
# Optional: Custom paths
OUTPUT_BASE_PATH=./custom_output
FRAME_FPS=0.2
MAX_FRAMES=20

# Optional: Ollama configuration
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=llama2
```

## Free Alternatives Used

### LLM Models
- **Ollama**: Local LLM models (llama2, mistral, etc.)
- **HuggingFace**: Free embedding models

### Speech Recognition
- **Google Speech Recognition**: Free tier (requires internet)
- **Whisper**: Free speech-to-text API

### Vector Database
- **LanceDB**: Open-source vector database

## Troubleshooting

### Common Issues

1. **FFmpeg not found:**
   - Ensure FFmpeg is installed and in your PATH
   - Restart your terminal after installation

2. **Ollama connection failed:**
   - Make sure Ollama is running: `ollama serve`
   - Check if the model is downloaded: `ollama list`

3. **Memory issues with large videos:**
   - Reduce `frame_fps` to extract fewer frames
   - Set `max_frames` to limit total frames

4. **Speech recognition fails:**
   - Check internet connection for Google Speech Recognition
   - Ensure audio file is valid and not corrupted

### Performance Tips

- Use lower FPS for longer videos
- Limit maximum frames for memory efficiency
- Process videos in smaller chunks if needed
- Use SSD storage for better I/O performance

## API Reference

### VideoProcessor Class

#### Methods

- `__init__(output_base_path)`: Initialize processor
- `download_video(url)`: Download YouTube video
- `extract_frames(video_path, fps)`: Extract frames from video
- `extract_audio(video_path)`: Extract audio from video
- `transcribe_audio(audio_path)`: Convert audio to text
- `create_multimodal_index(frame_paths, text)`: Create searchable index
- `query_index(index, query)`: Query the index
- `process_video(url, query)`: Complete processing pipeline

#### Parameters

- `output_base_path`: Base directory for output files
- `fps`: Frames per second for frame extraction
- `max_frames`: Maximum number of frames to extract

## Examples

### Example 1: Educational Video Analysis

```python
processor = VideoProcessor("./output")
video_url = "https://youtu.be/educational-video"
query = "What are the key concepts explained in this video?"

results = processor.process_video(video_url, query)
```

### Example 2: Frame Extraction Only

```python
processor = VideoProcessor("./output")
metadata = processor.download_video(video_url)
frames = processor.extract_frames(video_path, fps=1.0)  # 1 frame per second
```

### Example 3: Custom Processing Pipeline

```python
processor = VideoProcessor("./output")

# Step-by-step processing
metadata = processor.download_video(video_url)
frames = processor.extract_frames(video_path)
audio = processor.extract_audio(video_path)
text = processor.transcribe_audio(audio)
index = processor.create_multimodal_index(frames, text)

# Custom query
results = processor.query_index(index, "Your custom question")
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- LlamaIndex for the multimodal framework
- LanceDB for vector storage
- Ollama for local LLM capabilities
- HuggingFace for free embedding models