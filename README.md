## Local Installation

1. **Create a Virtual Environment:**

   ```bash
   python -m venv even
   source even/bin/activate
   pip install -r requirements.txt
   ```

2. **Start the Server Locally:**
   ```bash
   uvicorn app.main:app --reload
   ```