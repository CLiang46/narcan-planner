FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN useradd -m app
COPY --chown=app . .
USER app
RUN python fetch_data.py && python validate.py
EXPOSE 8501 8000
HEALTHCHECK CMD python -c "import urllib.request as u;u.urlopen('http://localhost:8501/_stcore/health')" || exit 1
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
