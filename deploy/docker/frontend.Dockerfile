# React+Vite frontend (Phase 5). Build static assets with Node, serve via nginx.
FROM node:22-slim AS build
WORKDIR /web
COPY services/frontend/web/package*.json ./
RUN npm ci
COPY services/frontend/web/ ./
# Bake the API base into the bundle (override at build time with --build-arg).
ARG VITE_RECSYS_API=/api
ENV VITE_RECSYS_API=${VITE_RECSYS_API}
RUN npm run build

FROM nginx:1.27-alpine
COPY --from=build /web/dist /usr/share/nginx/html
COPY deploy/docker/nginx.conf /etc/nginx/conf.d/default.conf
EXPOSE 80
