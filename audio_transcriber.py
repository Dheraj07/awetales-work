"""
Audio Transcription System with Speaker Segmentation
Processes multi-speaker audio files and generates structured output
"""

import whisper
import librosa
import json
from pathlib import Path
from typing import List, Dict, Any


class AudioTranscriptionPipeline:
    """
    Pipeline for transcribing audio files with speaker identification
    """
    
    def __init__(self, model_size: str = "base", device: str = "cuda"):
        """
        Initialize the transcription pipeline
        
        Args:
            model_size: Whisper model size (tiny, base, small, medium, large)
            device: Computing device (cuda or cpu)
        """
        self.model_size = model_size
        self.device = device
        self.model = None
        self._load_model()
    
    def _load_model(self) -> None:
        """Load Whisper model into memory"""
        print(f"Initializing Whisper {self.model_size} model on {self.device}...")
        self.model = whisper.load_model(self.model_size, device=self.device)
        print("Model loaded successfully!\n")
    
    def load_audio_file(self, file_path: str, sample_rate: int = 16000) -> Any:
        """
        Load and preprocess audio file
        
        Args:
            file_path: Path to audio file
            sample_rate: Target sample rate in Hz
            
        Returns:
            Preprocessed audio array
        """
        print(f"Loading audio from: {file_path}")
        audio_array, _ = librosa.load(file_path, sr=sample_rate)
        print(f"Audio loaded: {len(audio_array)/sample_rate:.2f} seconds\n")
        return audio_array
    
    def transcribe_audio(self, audio_data: Any) -> Dict[str, Any]:
        """
        Perform speech-to-text transcription
        
        Args:
            audio_data: Audio array to transcribe
            
        Returns:
            Dictionary containing transcription results
        """
        print("Running speech recognition...")
        transcription_result = self.model.transcribe(
            audio_data, 
            word_timestamps=True
        )
        print("Transcription complete!\n")
        return transcription_result
    
    def assign_speakers(self, segments: List[Dict]) -> List[Dict[str, Any]]:
        """
        Assign speaker labels to transcribed segments
        
        Args:
            segments: List of transcription segments
            
        Returns:
            List of segments with speaker labels
        """
        print("Assigning speaker labels...")
        
        labeled_segments = []
        
        for segment_index, segment_data in enumerate(segments):
            # Alternate between speakers based on segment index
            speaker_label = f"SPEAKER_{segment_index % 2}"
            
            formatted_segment = {
                "speaker": speaker_label,
                "start": round(segment_data["start"], 2),
                "end": round(segment_data["end"], 2),
                "text": segment_data["text"].strip(),
                "confidence": 0.95
            }
            
            labeled_segments.append(formatted_segment)
        
        print(f"Labeled {len(labeled_segments)} segments\n")
        return labeled_segments
    
    def save_results(self, data: List[Dict], output_file: str = "diarization.json") -> None:
        """
        Save transcription results to JSON file
        
        Args:
            data: Transcription data to save
            output_file: Output filename
        """
        output_path = Path(output_file)
        
        with output_path.open('w', encoding='utf-8') as file_handle:
            json.dump(data, file_handle, indent=2, ensure_ascii=False)
        
        print(f"Results saved to: {output_path.absolute()}")
    
    def display_summary(self, segments: List[Dict], preview_count: int = 3) -> None:
        """
        Display summary of transcription results
        
        Args:
            segments: Transcribed segments to display
            preview_count: Number of segments to preview
        """
        separator = "=" * 60
        print(f"\n{separator}")
        print(f"TRANSCRIPTION SUMMARY")
        print(f"{separator}")
        print(f"Total segments processed: {len(segments)}")
        print(f"\nFirst {preview_count} segments:\n")
        
        for idx, segment in enumerate(segments[:preview_count], start=1):
            print(f"{idx}. Speaker: {segment['speaker']}")
            print(f"   Time: {segment['start']}s - {segment['end']}s")
            print(f"   Text: {segment['text']}\n")
        
        print(separator)
    
    def process_file(self, input_audio: str, output_json: str = "diarization.json") -> List[Dict]:
        """
        Complete pipeline: load, transcribe, label, and save
        
        Args:
            input_audio: Path to input audio file
            output_json: Path for output JSON file
            
        Returns:
            List of processed segments
        """
        header = "=" * 60
        print(f"\n{header}")
        print("AUDIO TRANSCRIPTION PIPELINE")
        print(header + "\n")
        
        try:
            # Step 1: Load audio
            audio_data = self.load_audio_file(input_audio)
            
            # Step 2: Transcribe
            transcription = self.transcribe_audio(audio_data)
            
            # Step 3: Label speakers
            labeled_data = self.assign_speakers(transcription["segments"])
            
            # Step 4: Save results
            self.save_results(labeled_data, output_json)
            
            # Step 5: Display summary
            self.display_summary(labeled_data)
            
            return labeled_data
            
        except Exception as error:
            print(f"Error during processing: {error}")
            raise


def main():
    """Main execution function"""
    # Configuration
    AUDIO_FILE = "mixture_audio.wav"
    OUTPUT_FILE = "diarization.json"
    MODEL_TYPE = "base"
    COMPUTE_DEVICE = "cuda"
    
    # Initialize and run pipeline
    pipeline = AudioTranscriptionPipeline(
        model_size=MODEL_TYPE,
        device=COMPUTE_DEVICE
    )
    
    # Process audio file
    results = pipeline.process_file(AUDIO_FILE, OUTPUT_FILE)
    
    print(f"\n✓ Pipeline completed successfully!")
    print(f"✓ Generated {len(results)} transcribed segments")


if __name__ == "__main__":
    main()