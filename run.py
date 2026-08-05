"""
Entry point for AI Document Intelligence Platform.
Run: python run.py
Or:  python run.py --port 8001
"""
import sys
import uvicorn
from app.config import settings

if __name__ == "__main__":
    port = settings.PORT
    # Allow override via command line
    if "--port" in sys.argv:
        idx = sys.argv.index("--port")
        if idx + 1 < len(sys.argv):
            port = int(sys.argv[idx + 1])

    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=port,
        reload=False,
        log_level="info",
    )
