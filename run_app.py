import uvicorn
import webbrowser
import threading
import time

def start_server():
    # Run the FastAPI app via Uvicorn programmatically
    # We suppress logs for a cleaner desktop experience
    uvicorn.run("app:app", host="127.0.0.0", port=8000, log_level="warning")

def open_browser():
    # Give the server a second to start, then open the default browser
    time.sleep(1.5)
    webbrowser.open("http://127.0.0.1:8000")

if __name__ == "__main__":
    print("Starting NRL Match Predictor...")
    print("DO NOT CLOSE THIS WINDOW.")
    print("Opening application in your default web browser...")
    
    # Start the server in a background thread
    server_thread = threading.Thread(target=start_server, daemon=True)
    server_thread.start()
    
    # Open the browser in the main thread
    open_browser()
    
    # Keep the main thread alive so the server continues running
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nShutting down Predictor...")
