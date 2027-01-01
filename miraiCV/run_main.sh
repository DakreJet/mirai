#!/bin/bash
cd ~/vision_project
pkill -f "lanyard_view|plain_view" 2>/dev/null
pkill -f "venv/bin/python main.py" 2>/dev/null
sleep 2
nohup setsid venv/bin/python main.py > /tmp/main.log 2>&1 < /dev/null &
echo "detection started, log in /tmp/main.log"
echo "fisheye: http://$(hostname -I | awk '{print $NF}'):8091   narrow: http://$(hostname -I | awk '{print $NF}'):8090"
