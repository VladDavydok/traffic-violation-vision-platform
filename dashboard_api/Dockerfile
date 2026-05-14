FROM node:20-alpine

WORKDIR /app

RUN apk add --no-cache ffmpeg

COPY package.json /app/package.json
RUN npm install --omit=dev

COPY server.js /app/server.js

EXPOSE 8081

CMD ["npm", "start"]
