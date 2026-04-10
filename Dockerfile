# Distiller Pipeline Components
# Contains all Python scripts for the training data pipeline

FROM python:3.12-slim

WORKDIR /app

# Copy project files and install all dependencies
COPY . /app/
RUN pip install --no-cache-dir .

# Default command (overridden by component spec)
CMD ["python", "--version"]
