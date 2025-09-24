cat > /Users/oric/assignments/astra-sim/oric/Dockerfile.viz <<'EOF'
FROM astra-sim:latest
ENV MPLBACKEND=Agg
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends python3-pip python3-setuptools && rm -rf /var/lib/apt/lists/*
RUN pip3 install --no-cache-dir matplotlib seaborn pandas
WORKDIR /workspace/astra-sim
EOF

colima start
docker build -t astra-sim:viz -f /Users/oric/assignments/astra-sim/oric/Dockerfile.viz /Users/oric/assignments/astra-sim/oric
