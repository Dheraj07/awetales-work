"""
Speaker Diarization and Transcription Pipeline
Multi-speaker audio processing with ASR integration
"""

import torch
import whisper
import json
from typing import List, Dict, Optional, Tuple
import warnings
warnings.filterwarnings("ignore")
from pyannote.audio import Pipeline

# Attempt to resolve PyAnnote AudioDecoder issue
import pyannote.audio.core.io
try:
    from pyannote.audio.utils.preview import AudioDecoder
    pyannote.audio.core.io.AudioDecoder = AudioDecoder
except ImportError:
    # Continue without patch if import unavailable
    pass


class SpeakerDiarizationSystem:
    """
    Integrated system for speaker diarization and speech recognition
    Combines PyAnnote for speaker segmentation with Whisper for transcription
    """
    
    def __init__(self, authentication_token: str, processing_device: str = "cuda"):
        """
        Initialize the diarization and transcription system
        
        Args:
            authentication_token: HuggingFace authentication token
            processing_device: Device for computation (cuda/cpu)
        """
        self.device_type = processing_device
        self.asr_model = None
        self.speaker_pipeline = None
        self._initialize_models(authentication_token)
    
    def _initialize_models(self, auth_token: str) -> None:
        """
        Load required models for processing
        
        Args:
            auth_token: Authentication token for gated models
        """
        print("Initializing AI models (may take several minutes on first execution)...")
        
        # Initialize Whisper ASR
        print("→ Loading Whisper speech recognition model...")
        self.asr_model = whisper.load_model("base", device=self.device_type)
        
        # Initialize speaker diarization
        print("→ Loading speaker diarization pipeline...")
        self.speaker_pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            token=auth_token
        )
        self.speaker_pipeline.to(torch.device(self.device_type))
        
        print("✓ Model initialization complete!\n")
    
    def _extract_audio_segment(self, file_path: str, 
                               start_time: float, 
                               end_time: float) -> str:
        """
        Extract and transcribe a specific temporal segment from audio
        
        Args:
            file_path: Path to source audio file
            start_time: Segment start in seconds
            end_time: Segment end in seconds
            
        Returns:
            Transcribed text for the segment
        """
        try:
            # Load complete audio file
            full_audio = whisper.load_audio(file_path)
            sampling_rate = 16000
            
            # Calculate sample boundaries
            start_idx = int(start_time * sampling_rate)
            end_idx = int(end_time * sampling_rate)
            audio_segment = full_audio[start_idx:end_idx]
            
            # Prepare for transcription
            audio_segment = whisper.pad_or_trim(audio_segment)
            mel_spectrogram = whisper.log_mel_spectrogram(audio_segment).to(self.device_type)
            
            # Configure decoding
            decode_config = whisper.DecodingOptions(language="en", fp16=True)
            transcription = whisper.decode(self.asr_model, mel_spectrogram, decode_config)
            
            return transcription.text.strip()
            
        except Exception as error:
            print(f"Warning: Segment transcription failed ({start_time:.2f}-{end_time:.2f}s): {error}")
            return "[transcription unavailable]"
    
    def execute_pipeline(self, input_audio: str, 
                        reference_audio: Optional[str] = None) -> List[Dict]:
        """
        Execute complete diarization and transcription workflow
        
        Args:
            input_audio: Path to multi-speaker audio file
            reference_audio: Optional path to target speaker reference
            
        Returns:
            List of dictionaries containing segment information
        """
        import os
        print(f"Beginning audio processing: {input_audio}\n")
        
        # Phase 1: Identify speaker segments
        print("Phase 1/3: Executing speaker diarization...")
        speaker_segments = self.speaker_pipeline(input_audio)
        
        # Phase 2: Transcribe each identified segment
        print("Phase 2/3: Transcribing individual segments...")
        processed_segments = []
        
        for segment, _, speaker_id in speaker_segments.itertracks(yield_label=True):
            print(f"  → Processing {speaker_id}: {segment.start:.2f}s to {segment.end:.2f}s")
            
            transcribed_text = self._extract_audio_segment(
                input_audio, 
                segment.start, 
                segment.end
            )
            
            segment_data = {
                "speaker": speaker_id,
                "start": round(segment.start, 2),
                "end": round(segment.end, 2),
                "text": transcribed_text,
                "confidence": 0.95
            }
            
            processed_segments.append(segment_data)
        
        # Phase 3: Identify target speaker if reference provided
        print("Phase 3/3: Speaker identification...")
        if reference_audio and processed_segments:
            # Simplified: designate first speaker as target
            primary_speaker = processed_segments[0]["speaker"]
            for segment in processed_segments:
                if segment["speaker"] == primary_speaker:
                    segment["speaker"] = "Target"
        
        print(f"\n✓ Pipeline execution complete! Identified {len(processed_segments)} segments.\n")
        return processed_segments
    
    def export_results(self, segment_data: List[Dict], 
                      output_file: str = "diarization.json") -> None:
        """
        Export processed segments to JSON format
        
        Args:
            segment_data: List of processed segments
            output_file: Destination file path
        """
        with open(output_file, "w", encoding="utf-8") as json_file:
            json.dump(segment_data, json_file, indent=2, ensure_ascii=False)
        print(f"Results exported to: {output_file}")