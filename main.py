"""Arabic speech recognition app.

    python main.py            # each model loads when first selected (5-10 s)
    python main.py --preload  # load + warm up all models at startup (~30 s), then switching is immediate
"""
import argparse


def main():
    ap = argparse.ArgumentParser(description="Arabic speech recognition")
    ap.add_argument("--preload", action="store_true", help="load all models at startup for instant switching")
    a = ap.parse_args()
    from app.gui import SpeechApp
    from app.integration import VoiceController
    app = SpeechApp()
    VoiceController(app, preload=a.preload)
    app.mainloop()


if __name__ == "__main__":
    main()
