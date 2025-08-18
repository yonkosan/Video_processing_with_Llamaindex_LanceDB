#!/usr/bin/env python3
"""
Video Processing with LlamaIndex and LanceDB
This script processes videos by extracting frames, audio, and text, then creates a multimodal index for querying.
Uses free alternatives for LLM models and APIs.
"""

import os
import json
import logging
from pathlib import Path
from typing import List, Tuple, Dict, Any
import requests

# Video and audio processing libraries
from moviepy import VideoFileClip
import speech_recognition as sr
from PIL import Image
import matplotlib.pyplot as plt
import yt_dlp
import re

# LlamaIndex and vector store libraries
from llama_index.core.indices import MultiModalVectorStoreIndex
from llama_index.core import SimpleDirectoryReader
from llama_index.core import StorageContext
from llama_index.vector_stores.lancedb import LanceDBVectorStore
from llama_index.core.schema import ImageNode
from llama_index.core.response.notebook_utils import display_source_node

# Free LLM alternatives
try:
    from llama_index.llms.ollama import Ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False
    print("Warning: Ollama not available. Install llama-index-llms-ollama for local LLM support.")

try:
    from llama_index.embeddings.clip import ClipEmbedding
    MULTIMODAL_EMBEDDING_AVAILABLE = True
except ImportError as e:
    MULTIMODAL_EMBEDDING_AVAILABLE = False
    print(f"Warning: CLIP embeddings not available: {e}")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s')
logger = logging.getLogger(__name__)

class VideoProcessor:
    """Main class for processing videos and creating multimodal indices."""
    
    def __init__(self, output_base_path: str = "./output"):
        """
        Initialize the VideoProcessor.
        
        Args:
            output_base_path: Base directory for all output files
        """
        self.output_base_path = Path(output_base_path)
        self.video_path = self.output_base_path / "video"
        self.mixed_data_path = self.output_base_path / "mixed_data"
        self.lancedb_path = self.output_base_path / "lancedb"
        
        # Create necessary directories
        self._create_directories()
        
        # Initialize free LLM (Ollama - requires local installation)
        if OLLAMA_AVAILABLE:
            try:
                self.llm = Ollama(model="llava", request_timeout=120.0)
                logger.info("Using Ollama LLM (llava model)")
            except Exception as e:
                logger.warning(f"Ollama not available: {e}")
                self.llm = None
        else:
            self.llm = None
            logger.warning("Ollama not available - install llama-index-llms-ollama")
            
        # Initialize free embeddings
        if MULTIMODAL_EMBEDDING_AVAILABLE:
            try:
                model_name = "ViT-B/32"
                self.embeddings = ClipEmbedding(model_name=model_name, device="gpu")
                logger.info(f"Using CLIP embeddings with model: {model_name}")
            except Exception as e:
                logger.warning(f"CLIP embeddings not available: {e}")
                self.embeddings = None
        else:
            self.embeddings = None
            logger.warning("CLIP embeddings not available")
    
    def _create_directories(self):
        """Create necessary output directories."""
        for path in [self.output_base_path, self.video_path, self.mixed_data_path, self.lancedb_path]:
            path.mkdir(parents=True, exist_ok=True)
            logger.info(f"Created directory: {path}")
    
    def download_video(self, url: str) -> Tuple[Dict[str, Any], str]:
        """
        Download video from YouTube URL using yt-dlp.
        
        Args:
            url: YouTube video URL
            
        Returns:
            Tuple of (metadata, video_file_path)
        """
        try:
            logger.info(f"Downloading video from: {url}")
            
            # Use yt-dlp to extract video info without downloading
            ydl_opts = {'quiet': True}
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=False)
            
            # Get video metadata
            description = info.get("description", "")
            metadata = {
                "author": info.get("uploader", ""),
                "title": info.get("title", ""),
                "views": info.get("view_count", 0),
                "length": info.get("duration", 0),
                "description": description[:200] + "..." if len(description) > 200 else description
            }
            
            # Sanitize title to create a safe filename
            safe_title = re.sub(r'[^\w\s-]', '', metadata["title"])
            safe_title = safe_title.strip().replace(" ", "_")
            
            # Save the video
            video_file = self.video_path / f"{safe_title}.mp4.webm"
            ydl_opts = {
                'outtmpl': str(video_file),
                'quiet': False
            }
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([url])
            
            logger.info(f"Video downloaded successfully: {video_file}")
            return metadata, str(video_file)
            
        except Exception as e:
            logger.error(f"Error downloading video: {e}")
            raise
    
    def extract_frames(self, video_path: str, fps: float = 0.2) -> List[str]:
        """
        Extract frames from video at specified FPS.
        
        Args:
            video_path: Path to video file
            fps: Frames per second to extract
            
        Returns:
            List of frame file paths
        """
        print(video_path)
        try:
            logger.info(f"Extracting frames from video at {fps} FPS, i.e., 1 frame per {1/fps} seconds")
            clip = VideoFileClip(video_path)
            
            # Create frames directory
            frames_dir = self.mixed_data_path / "frames"
            frames_dir.mkdir(exist_ok=True)
            
            # Extract frames
            frame_paths = []
            frame_count = 0
            
            for t in range(0, int(clip.duration), int(1/fps)):
                frame = clip.get_frame(t)
                frame_path = frames_dir / f"frame_{frame_count:04d}.png"
                
                # Convert numpy array to PIL Image and save
                pil_image = Image.fromarray(frame)
                pil_image.save(frame_path)
                frame_paths.append(str(frame_path))
                frame_count += 1
                
                if frame_count >= 150:  # Limit to 20 frames to avoid memory issues
                    break
            
            clip.close()
            logger.info(f"Extracted {len(frame_paths)} frames")
            return frame_paths
            
        except Exception as e:
            logger.error(f"Error extracting frames: {e}")
            raise
    
    def extract_audio(self, video_path: str) -> str:
        """
        Extract audio from video file.
        
        Args:
            video_path: Path to video file
            
        Returns:
            Path to extracted audio file
        """
        try:
            logger.info("Extracting audio from video")
            clip = VideoFileClip(video_path)
            
            if clip.audio is None:
                logger.warning("No audio found in video")
                return ""
            
            audio_path = self.mixed_data_path / "audio.wav"
            clip.audio.write_audiofile(str(audio_path))
            clip.close()
            
            logger.info(f"Audio extracted successfully: {audio_path}")
            return str(audio_path)
            
        except Exception as e:
            logger.error(f"Error extracting audio: {e}")
            return ""
    
    def transcribe_audio(self, audio_path: str) -> str:
        """
        Transcribe audio to text using free speech recognition.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Transcribed text
        """
        if not audio_path:
            return ""
            
        try:
            logger.info("Transcribing audio to text")
            recognizer = sr.Recognizer()
            
            with sr.AudioFile(audio_path) as source:
                audio_data = recognizer.record(source)
                
                # Try multiple free speech recognition services
                try:
                    # Try Google's free speech recognition (requires internet)
                    text = recognizer.recognize_google(audio_data)
                    logger.info("Used Google Speech Recognition")
                except sr.UnknownValueError:
                    logger.warning("Google Speech Recognition could not understand audio")
                    text = ""
                except sr.RequestError:
                    logger.warning("Google Speech Recognition service unavailable")
                    text = ""
                
                # Alternative: Use Whisper API (free tier available)
                if not text:
                    try:
                        text = recognizer.recognize_whisper(audio_data)
                        logger.info("Used Whisper Speech Recognition")
                    except Exception as e:
                        logger.warning(f"Whisper recognition failed: {e}")
                        text = ""
            
            return text
            
        except Exception as e:
            logger.error(f"Error transcribing audio: {e}")
            return ""
    
    def save_text_data(self, text: str, metadata: Dict[str, Any]):
        """Save transcribed text and metadata to file."""
        try:
            text_file = self.mixed_data_path / "transcript.txt"
            with open(text_file, "w", encoding="utf-8") as f:
                f.write(f"Video Title: {metadata.get('title', 'Unknown')}\n")
                f.write(f"Author: {metadata.get('author', 'Unknown')}\n")
                f.write(f"Length: {metadata.get('length', 0)} seconds\n")
                f.write(f"Views: {metadata.get('views', 0)}\n")
                f.write("-" * 50 + "\n")
                f.write(text)
            
            logger.info(f"Text data saved to: {text_file}")
            
        except Exception as e:
            logger.error(f"Error saving text data: {e}")
    
    def create_multimodal_index(self, frame_paths: List[str], text: str) -> MultiModalVectorStoreIndex:
        """
        Create multimodal index from frames and text.
        
        Args:
            frame_paths: List of frame file paths
            text: Transcribed text
            
        Returns:
            Multimodal vector store index
        """
        print(len(text[:300].split(" ")),len(text[:500].split(" ")))
        text = text[:400]
        
        try:
            logger.info("Creating multimodal index")
            
            # Create LanceDB vector stores
            text_store = LanceDBVectorStore(
                uri=str(self.lancedb_path),
                table_name="text_collection"
            )
            
            image_store = LanceDBVectorStore(
                uri=str(self.lancedb_path),
                table_name="image_collection"
            )
            
            # Create storage context
            storage_context = StorageContext.from_defaults(
                vector_store=text_store,
                image_store=image_store
            )
            
            # Load documents
            documents = []
            
            # Add text document
            if text and text.strip():
                # Create text file if it doesn't exist
                text_file = self.mixed_data_path / "transcript.txt"
                text_file.parent.mkdir(parents=True, exist_ok=True)
                
                with open(text_file, "w", encoding="utf-8") as f:
                    f.write(text)
                
                # Only add text docs if file exists and has content
                if text_file.exists() and text_file.stat().st_size > 0:
                    try:
                        # FIX: Normalize Windows paths to forward slashes
                        normalized_path = str(text_file).replace('\\', '/')
                        text_docs = SimpleDirectoryReader(input_files=[normalized_path]).load_data()
                        documents.extend(text_docs)
                        logger.info(f"Added text document: {text_file}")
                    except Exception as e:
                        logger.warning(f"Could not load text document: {e}")
                else:
                    logger.warning("Text file is empty or does not exist")
            
            # Add image documents
            if frame_paths:
                # Filter out non-existent files
                existing_frames = [f for f in frame_paths if Path(f).exists()]
                if existing_frames:
                    try:
                        # FIX: Normalize Windows paths to forward slashes
                        normalized_frames = [f.replace('\\', '/') for f in existing_frames]
                        image_docs = SimpleDirectoryReader(input_files=normalized_frames).load_data()
                        documents.extend(image_docs)
                        logger.info(f"Added {len(existing_frames)} image documents")
                    except Exception as e:
                        logger.warning(f"Could not load image documents: {e}")
                else:
                    logger.warning("No existing frame files found")
            
            # Check if we have any documents
            if not documents:
                logger.warning("No documents to index - creating empty index")
                documents = []
            
            # Limit context length to prevent overflow
            max_context_length = 500
            
            # Truncate documents if they're too long
            if documents:
                for doc in documents:
                    if hasattr(doc, 'text') and len(doc.text) > max_context_length:
                        doc.text = doc.text[:max_context_length] + "..."
                        logger.info(f"Truncated document to {max_context_length} characters")
            
            # Create index
            index = MultiModalVectorStoreIndex.from_documents(
                documents,
                storage_context=storage_context,
                embed_model=self.embeddings,
                llm=self.llm
            )
            
            logger.info("Multimodal index created successfully")
            return index
            
        except Exception as e:
            logger.error(f"Error creating multimodal index: {e}")
            raise
    
    def query_index(self, index: MultiModalVectorStoreIndex, query: str) -> Tuple[List[str], List[str]]:
        """
        Query the multimodal index.
        
        Args:
            index: Multimodal index to query
            query: Query string
            
        Returns:
            Tuple of (image_paths, text_results)
        """
        try:
            logger.info(f"Querying index with: {query}")
            
            # Create retriever
            retriever = index.as_retriever(
                similarity_top_k=3,
                image_similarity_top_k=5
            )
            
            # Retrieve results
            results = retriever.retrieve(query)
            
            # Separate image and text results
            image_paths = []
            text_results = []
            
            for result in results:
                if isinstance(result.node, ImageNode):
                    image_paths.append(result.node.metadata.get("file_path", ""))
                else:
                    text_results.append(result.text)
            
            logger.info(f"Retrieved {len(image_paths)} images and {len(text_results)} text results")
            return image_paths, text_results
            
        except Exception as e:
            logger.error(f"Error querying index: {e}")
            return [], []
    
    def display_frames(self, frame_paths: List[str], max_frames: int = 6):
        """Display extracted frames in a grid."""
        try:
            if not frame_paths:
                logger.warning("No frames to display")
                return
            
            # Limit number of frames to display
            display_paths = frame_paths[:max_frames]
            
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            fig.suptitle("Extracted Video Frames", fontsize=16)
            
            for i, frame_path in enumerate(display_paths):
                if i >= max_frames:
                    break
                    
                row = i // 3
                col = i % 3
                
                try:
                    image = Image.open(frame_path)
                    axes[row, col].imshow(image)
                    axes[row, col].set_title(f"Frame {i+1}")
                    axes[row, col].axis('off')
                except Exception as e:
                    logger.warning(f"Could not display frame {frame_path}: {e}")
                    axes[row, col].text(0.5, 0.5, f"Error loading frame {i+1}", 
                                      ha='center', va='center', transform=axes[row, col].transAxes)
            
            plt.tight_layout()
            plt.show()
            
        except Exception as e:
            logger.error(f"Error displaying frames: {e}")
    
    def process_video(self, video_url: str, query: str = None):
        """
        Main method to process a video from start to finish.
        
        Args:
            video_url: YouTube video URL
            query: Optional query to run against the processed video
        """
        try:
            logger.info("Starting video processing pipeline")
            
            # Step 1: Download video
            metadata, video_file = self.download_video(video_url)
            
            # Step 2: Extract frames
            frame_paths = self.extract_frames(video_file)
            
            # Step 3: Extract and transcribe audio
            audio_path = self.extract_audio(video_file)
            text = self.transcribe_audio(audio_path)
            
            # Step 4: Save text data
            self.save_text_data(text, metadata)
            
            # Step 5: Display frames
            self.display_frames(frame_paths)
            
            # Step 6: Create multimodal index
            index = self.create_multimodal_index(frame_paths, text)
            
            # Step 7: Query if provided
            if query:
                image_paths, text_results = self.query_index(index, query)
                logger.info(f"Query results - Images: {len(image_paths)}, Text: {len(text_results)}")
                
                # Display query results
                if text_results:
                    print("\n" + "="*50)
                    print("QUERY RESULTS:")
                    print("="*50)
                    for i, result in enumerate(text_results, 1):
                        print(f"\n{i}. {result}")
                
                if image_paths:
                    print(f"\nRelevant frames: {len(image_paths)}")
            
            # Cleanup audio file
            if audio_path and os.path.exists(audio_path):
                os.remove(audio_path)
                logger.info("Audio file cleaned up")
            
            logger.info("Video processing completed successfully")
            
        except Exception as e:
            logger.error(f"Error in video processing pipeline: {e}")
            raise

def main():
    """Main function to run the video processor."""
    # Example usage
    video_url = "https://youtu.be/3dhcmeOTZ_Q?si=bX7IfA5mTXZxTQbo"
    query = "give the general expression of linear regression equation"
    
    try:
        # Initialize processor
        processor = VideoProcessor("./output")
        
        # Process video
        processor.process_video(video_url, query)
        
    except Exception as e:
        logger.error(f"Main execution failed: {e}")
        print(f"Error: {e}")
        print("\nTroubleshooting tips:")
        print("1. Make sure you have all required packages installed")
        print("2. Check if Ollama is running locally (for free LLM)")
        print("3. Ensure you have sufficient disk space")
        print("4. Check internet connection for video download")

if __name__ == "__main__":
    main()
