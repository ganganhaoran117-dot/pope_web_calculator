# Render Deployment

1. Push `pope_web_calculator` to a GitHub repository.
2. Create a new Render Web Service.
3. Use the following build command:

```bash
pip install -r requirements.txt
```

4. Use the following start command:

```bash
streamlit run app.py --server.port $PORT --server.address 0.0.0.0
```

5. Deploy and copy the public Render URL after the service is live.
