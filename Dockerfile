FROM python:3.9-slim
 
# Install system dependencies required for building wheels and running insightface
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    libgl1-mesa-glx \
    libglib2.0-0 \
    git \
    wget \
    && rm -rf /var/lib/apt/lists/*
 
# Upgrade pip
RUN pip install --upgrade pip
 
# Set working directory
WORKDIR /app
 
# Copy project files
COPY . .
 
# Install Python dependencies
RUN pip install -r requirements.txt
 
# Expose the port
EXPOSE 6998
 
# Run the application
CMD ["python", "app/main.py"]