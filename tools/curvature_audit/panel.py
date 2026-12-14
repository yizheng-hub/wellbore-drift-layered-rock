"""Read archived choices without importing the live API client."""
from pathlib import Path
import hashlib,sys,json
A=Path(__file__).resolve().parents[2]/"output/knowledge_discovery/eq10_audit_20261214"
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
