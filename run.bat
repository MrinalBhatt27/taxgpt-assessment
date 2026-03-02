@echo off
REM TaxGPT Chatbot - Windows run script
if not exist venv (
    echo Creating virtual environment...
    python -m venv venv
)
call venv\Scripts\activate.bat
pip install -r requirements.txt -q
python main.py --mode api %*
