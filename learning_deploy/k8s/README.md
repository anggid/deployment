# Kubernetes Deployment

Gunakan file `all.yaml` di folder ini untuk menjalankan semua resources Kubernetes sekaligus.

## Langkah

### 1. Build image lokal

Dari folder `learning_deploy/`:

```bash
docker build -t classification-api:latest ./api
docker build -t classification-mlflow:latest ./mlflow
docker build -t classification-jenkins:latest ./jenkins
```

Jika menggunakan Minikube:

```bash
eval $(minikube docker-env)
```

### 2. Deploy

```bash
kubectl apply -f all.yaml
```

### 3. Verifikasi

```bash
kubectl get pods
kubectl get svc
```

### 4. Port-forward

```bash
kubectl port-forward svc/api-service 8000:8000
kubectl port-forward svc/mlflow-service 5001:5001
kubectl port-forward svc/jenkins-service 8080:8080
kubectl port-forward svc/prometheus-service 9090:9090
kubectl port-forward svc/grafana-service 3000:3000
```

### 5. Akses layanan

- FastAPI: `http://localhost:8000`
- Mlflow: `http://localhost:5001`
- Jenkins: `http://localhost:8080`
- Prometheus: `http://localhost:9090`
- Grafana: `http://localhost:3000`

### 6. Hapus deployment

```bash
kubectl delete -f all.yaml
```
