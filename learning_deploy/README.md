# Deployment Project

## Overview

Proyek ini menyediakan dua pilihan deployment untuk stack berikut:
- FastAPI API klasifikasi
- Mlflow experiment tracking
- Jenkins CI/CD
- Prometheus monitoring
- Grafana dashboard

Semua konfigurasi dan manifest ada di folder `learning_deploy/`.

## Prasyarat

- Docker
- Docker Compose
- `kubectl` (opsional untuk Kubernetes)
- Kubernetes cluster (opsional untuk Kubernetes)

### Cara memenuhi prasyarat Kubernetes

Jika ingin menggunakan Kubernetes, pilih salah satu dari opsi berikut:

1. **Docker Desktop** (macOS/Windows)
   - Install Docker Desktop.
   - Aktifkan Kubernetes di menu Settings / Preferences > Kubernetes.
   - `kubectl` akan otomatis tersedia jika sudah diinstal Docker Desktop.

2. **Minikube**
   - Install `kubectl`:
     ```bash
     brew install kubectl
     ```
   - Install `minikube`:
     ```bash
     brew install minikube
     ```
   - Jalankan cluster:
     ```bash
     minikube start
     ```

3. **Kind** (Kubernetes in Docker)
   - Install `kubectl`:
     ```bash
     brew install kubectl
     ```
   - Install `kind`:
     ```bash
     brew install kind
     ```
   - Buat cluster:
     ```bash
     kind create cluster
     ```

Setelah cluster siap, verifikasi dengan:

```bash
kubectl cluster-info
kubectl get nodes
```

## A. Docker Compose

### 1. Masuk ke folder project

```bash
cd ~/deployment/learning_deploy
```

### 2. Buat file `.env`

Isi file `.env`:

```env
API_PORT=8000
MLFLOW_PORT=5001
JENKINS_PORT=8080
```

### 3. Jalankan Docker Compose

```bash
docker compose up --build -d
```

### 4. Tunggu sampai semua container berjalan

Periksa status:

```bash
docker compose ps
```

Jika semua status adalah `Up`, buka browser:

- FastAPI API: `http://localhost:8000`
- FastAPI docs: `http://localhost:8000/docs`
- Mlflow UI: `http://localhost:5001`
- Jenkins: `http://localhost:8080`

### 5. Hentikan stack

```bash
docker compose down
```

> Prometheus dan Grafana hanya tersedia jika menjalankan Kubernetes.

## B. Kubernetes

Semua manifest Kubernetes ada di `learning_deploy/k8s/`.

### 1. Pastikan cluster siap

Verifikasi cluster:

```bash
kubectl cluster-info
kubectl get nodes
```

Jika belum ada cluster, gunakan Docker Desktop, Minikube, atau Kind.

### 2. Build image lokal

Jalankan dari folder `learning_deploy/`:

```bash
docker build -t classification-api:latest ./api
docker build -t classification-mlflow:latest ./mlflow
docker build -t classification-jenkins:latest ./jenkins
```

Jika menggunakan Minikube:

```bash
eval $(minikube docker-env)
```

### 3. Deploy manifest

```bash
cd ~/deployment/learning_deploy/k8s
kubectl apply -f all.yaml
```

### 4. Tunggu sampai pod siap

Periksa pod:

```bash
kubectl get pods
```

Tunggu sampai semua pod berstatus `Running` dan `READY` `1/1`.

Jika ada pod `Pending`, jalankan:

```bash
kubectl describe pod <pod-name>
```

### 5. Port-forward ke localhost

Jalankan perintah ini di terminal terpisah: 

```bash
kubectl port-forward svc/api-service 8000:8000
```

Buka terminal baru untuk masing-masing service:

```bash
kubectl port-forward svc/mlflow-service 5001:5001
kubectl port-forward svc/jenkins-service 8080:8080
kubectl port-forward svc/prometheus-service 9090:9090
kubectl port-forward svc/grafana-service 3000:3000
```

### 6. Akses layanan

- FastAPI: `http://localhost:8000`
- Mlflow: `http://localhost:5001`
- Jenkins: `http://localhost:8080`
- Prometheus: `http://localhost:9090`
- Grafana: `http://localhost:3000`

### 7. Hapus deployment

```bash
kubectl delete -f all.yaml
```

## Catatan

- Jalankan hanya satu metode deployment: Docker Compose atau Kubernetes.
- Untuk Jenkins awal, password tersimpan di container pada `/var/jenkins_home/secrets/initialAdminPassword`.
- Jika port sudah digunakan, hentikan aplikasi lain atau ubah nilai di `.env`.
- Jika `kubectl port-forward` gagal, pastikan pod sudah `Running` terlebih dahulu.
