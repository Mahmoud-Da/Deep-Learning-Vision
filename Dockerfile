FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

WORKDIR /app

RUN pip install --no-cache-dir pipenv

COPY Pipfile ./
RUN pipenv install --system --skip-lock

COPY . .

RUN mkdir -p data models

CMD ["python", "-m", "src.train"]