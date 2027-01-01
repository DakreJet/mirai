#!/bin/bash
cd ~/vision_project
nohup setsid venv/bin/python lanyard_view.py > /tmp/view_narrow.log 2>&1 < /dev/null &
nohup setsid venv/bin/python -c 'import threading, lanyard_view as v; v.CAM = 0; v.PORT = 8091; threading.Thread(target=v.loop, daemon=True).start(); v.ThreadingHTTPServer(("0.0.0.0", v.PORT), v.Handler).serve_forever()' > /tmp/view_fisheye.log 2>&1 < /dev/null &
echo "narrow (faces + lanyards): http://$(hostname -I | awk '{print $NF}'):8090"
echo "fisheye:                   http://$(hostname -I | awk '{print $NF}'):8091"
