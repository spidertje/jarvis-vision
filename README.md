# Jarvis Vision

Face recognition for Jarvis profile switching using OpenCV (LBPH) and MariaDB.

## Commands

```
python3 jarvis_vision.py add <name>
python3 jarvis_vision.py watch [--api URL]
python3 jarvis_vision.py list
python3 jarvis_vision.py delete <name>
```

## Requirements

- opencv-contrib-python
- pymysql
- MariaDB instance with `jarvis` database

## Schema

The `face_model` table stores LBPH histograms serialised as LONGBLOB.
