# Video Processing with LlamaIndex and LanceDB

This project processes videos by extracting frames, audio, and text, then creates a multimodal index for intelligent querying. It uses free alternatives for LLM models and APIs.

## Features

- **Video Processing**: Download YouTube videos using yt-dlp and extract frames at configurable FPS
- **Audio Extraction**: Extract audio from videos and transcribe to text
- **Multimodal Indexing**: Create searchable indices from video frames and transcribed text
- **Free LLM Integration**: Uses Ollama (local) and CLIP embeddings
- **Intelligent Querying**: Query the processed video content using natural language
- **Windows Path Compatibility**: Fixed path handling for Windows systems
- **Context Length Management**: Automatic truncation to prevent overflow errors

## Prerequisites

- Python 3.8+
- yt-dlp (for video downloading and processing)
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

4. **Install yt-dlp (if not already installed):**
   ```bash
   pip install yt-dlp
   ```

5. **Install Ollama (Optional - for local LLM):**
   - Download from [Ollama website](https://ollama.ai/)
   - Install and run: `ollama run llava` (recommended for multimodal processing)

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
processor = VideoProcessor("./output")

# Process without query
processor.process_video(video_url)

# Query existing index
index = processor.create_multimodal_index(frame_paths, text)
results = processor.query_index(index, "Your question here")
```

## Configuration

### Output Directory Structure
output/
├── video/ # Downloaded videos (via yt-dlp)
├── mixed_data/ # Extracted frames and transcripts
│ ├── frames/ # Video frames (PNG format)
│ ├── audio.wav # Extracted audio (temporary)
│ └── transcript.txt # Transcribed text with metadata
└── lancedb/ # Vector database files


### Environment Variables

Create a `.env` file for custom configurations:

```env
# Optional: Custom paths
OUTPUT_BASE_PATH=./custom_output
FRAME_FPS=0.2
MAX_FRAMES=20

# Optional: Ollama configuration
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=llava
```

## Free Alternatives Used

### LLM Models
- **Ollama**: Local LLM models (llava recommended for multimodal)
- **CLIP**: Multimodal embeddings for images and text

### Video Processing
- **yt-dlp**: Advanced video downloading and processing (replaces ffmpeg)
- **moviepy**: Video frame extraction and audio processing

### Speech Recognition
- **Google Speech Recognition**: Free tier (requires internet)
- **Whisper**: Free speech-to-text API

### Vector Database
- **LanceDB**: Open-source vector database

## Recent Updates & Fixes

### ✅ **Fixed Issues:**
- **Windows Path Compatibility**: Normalized backslashes to forward slashes
- **Context Length Overflow**: Added automatic document truncation (4000 chars)
- **File Creation Errors**: Fixed directory vs file creation conflicts
- **Import Errors**: Corrected CLIP embedding imports
- **Memory Management**: Limited frame extraction to 20 frames
- **Video Download**: Switched from ffmpeg to yt-dlp for better reliability

### 🔧 **Technical Improvements:**
- **Path Normalization**: `str(text_file).replace('\\', '/')`
- **Context Limits**: `max_context_length = 4000`
- **Error Handling**: Enhanced try-catch blocks with specific warnings
- **File Validation**: Check file existence and size before processing
- **yt-dlp Integration**: More robust video downloading with metadata extraction

## Troubleshooting

### Common Issues

1. **yt-dlp not found:**
   - Ensure yt-dlp is installed: `pip install yt-dlp`
   - Check if it's in your PATH: `yt-dlp --version`

2. **Video download fails:**
   - Check internet connection
   - Verify the YouTube URL is valid and accessible
   - Some videos may have restrictions (age, region, etc.)

3. **Ollama connection failed:**
   - Make sure Ollama is running: `ollama serve`
   - Check if the model is downloaded: `ollama list`
   - Use `ollama run llava` for multimodal support

4. **Memory issues with large videos:**
   - Frame limit is set to 20 frames (configurable in code)
   - FPS is set to 0.2 (1 frame every 5 seconds)

5. **Speech recognition fails:**
   - Check internet connection for Google Speech Recognition
   - Ensure audio file is valid and not corrupted

6. **Path-related errors:**
   - The code now automatically normalizes Windows paths
   - All file operations use proper pathlib handling

### Performance Tips

- Use lower FPS for longer videos (default: 0.2 FPS)
- Frame limit is set to 20 to prevent memory issues
- Context length is limited to 4000 characters
- Use SSD storage for better I/O performance
- yt-dlp provides better download speeds and reliability than ffmpeg

## API Reference

### VideoProcessor Class

#### Methods

- `__init__(output_base_path)`: Initialize processor
- `download_video(url)`: Download YouTube video using yt-dlp
- `extract_frames(video_path, fps)`: Extract frames from video using moviepy
- `extract_audio(video_path)`: Extract audio from video using moviepy
- `transcribe_audio(audio_path)`: Convert audio to text
- `create_multimodal_index(frame_paths, text)`: Create searchable index
- `query_index(index, query)`: Query the index
- `process_video(url, query)`: Complete processing pipeline

#### Parameters

- `output_base_path`: Base directory for output files
- `fps`: Frames per second for frame extraction (default: 0.2)
- `max_frames`: Maximum number of frames to extract (default: 20)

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
metadata, video_file = processor.download_video(video_url)
frames = processor.extract_frames(video_file, fps=1.0)  # 1 frame per second
```

### Example 3: Custom Processing Pipeline

```python
processor = VideoProcessor("./output")

# Step-by-step processing
metadata, video_file = processor.download_video(video_url)
frames = processor.extract_frames(video_file)
audio = processor.extract_audio(video_file)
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
- CLIP for multimodal embeddings
- yt-dlp for reliable video downloading and processing
- moviepy for video frame extraction and audio processing
