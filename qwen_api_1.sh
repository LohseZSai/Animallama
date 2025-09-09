#!/bin/bash
for (( i = 24; i < 49; i++ )); do
    proxychains4 python qwen_api.py --split $i
done
