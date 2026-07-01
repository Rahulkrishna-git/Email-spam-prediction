import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from classifier import NaiveBayesClassifier
from dataset import INITIAL_DATASET

# Initialize classifier and train with seed data
classifier = NaiveBayesClassifier()
classifier.train(INITIAL_DATASET)

class SpamClassifierHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        # Map URL path to static files
        path = self.path
        if path == '/' or path == '/index.html':
            self.serve_file('static/index.html', 'text/html')
        elif path == '/style.css':
            self.serve_file('static/style.css', 'text/css')
        elif path == '/app.js':
            self.serve_file('static/app.js', 'application/javascript')
        elif path == '/api/stats':
            self.send_json(classifier.get_stats())
        else:
            self.send_error(404, "File Not Found")
            
    def do_POST(self):
        content_length = int(self.headers.get('Content-Length', 0))
        post_data = self.rfile.read(content_length)
        
        try:
            data = json.loads(post_data.decode('utf-8'))
        except json.JSONDecodeError:
            self.send_error(400, "Invalid JSON")
            return
            
        if self.path == '/api/predict':
            text = data.get('text', '')
            result = classifier.predict(text)
            self.send_json(result)
        elif self.path == '/api/train':
            text = data.get('text', '')
            label = data.get('label', '')
            if not text or label not in ['spam', 'ham']:
                self.send_error(400, "Missing or invalid training fields")
                return
            classifier.train_single(text, label)
            self.send_json({'status': 'success', 'stats': classifier.get_stats()})
        else:
            self.send_error(404, "Not Found")
            
    def serve_file(self, file_path, content_type):
        # Resolve path relative to this script's directory
        script_dir = os.path.dirname(os.path.abspath(__file__))
        abs_path = os.path.join(script_dir, file_path)
        
        if not os.path.exists(abs_path):
            self.send_error(404, f"File {file_path} not found")
            return
            
        self.send_response(200)
        self.send_header('Content-Type', content_type)
        self.send_header('Cache-Control', 'no-store, no-cache, must-revalidate')
        self.end_headers()
        with open(abs_path, 'rb') as f:
            self.wfile.write(f.read())
            
    def send_json(self, data):
        response_bytes = json.dumps(data).encode('utf-8')
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', len(response_bytes))
        self.end_headers()
        self.wfile.write(response_bytes)

def run(port=8000):
    server_address = ('', port)
    httpd = HTTPServer(server_address, SpamClassifierHandler)
    print(f"Spam Classifier Server running on http://localhost:{port}/ ...")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server...")
        httpd.server_close()

if __name__ == '__main__':
    run()
