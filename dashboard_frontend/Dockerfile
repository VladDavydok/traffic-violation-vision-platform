FROM node:20-alpine AS build

WORKDIR /app

COPY package.json /app/package.json
RUN npm install

COPY index.html /app/index.html
COPY vite.config.js /app/vite.config.js
COPY src /app/src

RUN npm run build

FROM nginx:1.27-alpine

COPY --from=build /app/dist /usr/share/nginx/html
COPY nginx.conf /etc/nginx/conf.d/default.conf

EXPOSE 80
