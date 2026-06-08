#!/bin/sh
GOOS=linux GOARCH=amd64 go build -trimpath -ldflags="-s -w" -o rfheatmap-linux-amd64
GOOS=linux GOARCH=arm64 go build -trimpath -ldflags="-s -w" -o rfheatmap-linux-arm64
GOOS=openbsd GOARCH=amd64 go build -trimpath -ldflags="-s -w" -o rfheatmap-openbsd-arm64

