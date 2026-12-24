FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .
ENV CHECKPOINT_PATH=/models/best.pt
EXPOSE 8000
CMD ["uvicorn", "plant_vit.api:app", "--host", "0.0.0.0", "--port", "8000"]
