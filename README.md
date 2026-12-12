# MC6106 Machine Learning Assignment

This Flask application uses the included `breast_cancer.csv` file for all three assignment questions. The CSV is loaded once at application startup. There is no upload or download step.

## VS Code setup on Windows

1. Open this project folder in VS Code.
2. Open **Terminal → New Terminal**.
3. Create a virtual environment:

   ```powershell
   py -m venv .venv
   ```

4. Activate the environment:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

5. Install dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

6. Start the application:

   ```powershell
   python app.py
   ```

7. Open `http://127.0.0.1:5000` in a browser and click one Run button.
