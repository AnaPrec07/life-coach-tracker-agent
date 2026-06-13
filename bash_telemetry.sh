#!/usr/bin/env bash
export GOOGLE_CLOUD_PROJECT=life-coach-tracker
export GOOGLE_CLOUD_LOCATION=us-central1
export GOOGLE_GENAI_USE_VERTEXAI=TRUE

export OTEL_SERVICE_NAME=life-coach-tracker-agent
export OTEL_PYTHON_LOGGING_AUTO_INSTRUMENTATION_ENABLED=true
export OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=true

# Prevent ADK instrumentation from overwhelming span attribute limits.
export ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS=true

adk web --otel_to_cloud