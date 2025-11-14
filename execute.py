"""
Command-line interface for speaker diarization system
Handles user input and orchestrates pipeline execution
"""

import sys
import os
from speaker_pipeline import SpeakerDiarizationSystem
from config import HF_TOKEN, DEVICE


def display_banner():
    """Display application header"""
    separator = "=" * 60
    print(separator)
    print("SPEAKER DIARIZATION & TRANSCRIPTION SYSTEM")
    print("Awetales Technical Challenge - Neural Pipeline")
    print(separator + "\n")


def validate_arguments():
    """
    Validate and parse command-line arguments
    
    Returns:
        Tuple of (audio_file, target_file)
    """
    if len(sys.argv) < 2:
        print("Command format: python execute.py <audio_file> [optional_target_sample]")
        print("Example usage: python execute.py recording.wav")
        sys.exit(1)
    
    primary_audio = sys.argv[1]
    reference_audio = sys.argv[2] if len(sys.argv) > 2 else None
    
    # Verify file existence
    if not os.path.exists(primary_audio):
        print(f"Error: Cannot locate audio file '{primary_audio}'")
        sys.exit(1)
    
    return primary_audio, reference_audio


def display_results(segments: list, preview_limit: int = 3):
    """
    Display formatted results summary
    
    Args:
        segments: List of processed segments
        preview_limit: Number of segments to preview
    """
    divider = "=" * 60
    print(f"\n{divider}")
    print("PROCESSING RESULTS")
    print(divider)
    print(f"Total segments identified: {len(segments)}")
    print(f"\nPreview (first {preview_limit} segments):")
    
    for idx, segment in enumerate(segments[:preview_limit], start=1):
        print(f"\n{idx}. Speaker: {segment['speaker']}")
        print(f"   Timeframe: {segment['start']}s - {segment['end']}s")
        print(f"   Transcription: {segment['text']}")
        print(f"   Confidence: {segment['confidence']}")
    
    print(f"\n{divider}")
    print("✓ Complete results available in diarization.json")
    print(divider)


def run_application():
    """Main application entry point"""
    # Display header
    display_banner()
    
    # Parse command-line inputs
    audio_input, target_input = validate_arguments()
    
    # Initialize processing system
    print("Setting up processing pipeline...\n")
    diarization_system = SpeakerDiarizationSystem(
        authentication_token=HF_TOKEN,
        processing_device=DEVICE
    )
    
    # Execute pipeline
    processed_data = diarization_system.execute_pipeline(
        input_audio=audio_input,
        reference_audio=target_input
    )
    
    # Export results
    diarization_system.export_results(
        segment_data=processed_data,
        output_file="diarization.json"
    )
    
    # Display summary
    display_results(processed_data)


if __name__ == "__main__":
    run_application()