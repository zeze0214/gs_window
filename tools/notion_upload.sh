#!/usr/bin/env bash
# tools/notion_upload.sh <file_upload_id> <bearer token> <local file>   (single-part upload, <= 20 MiB)
r=$(curl -s -m 180 -X POST "https://api.notion.com/v1/mcp/file_uploads/$1/send" -H "authorization: Bearer $2" -F "file=@$3")
echo "$(basename "$3"): $(echo "$r" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get('status') or d.get('message') or d, '|', d.get('markdown_source') or d.get('suggested_markdown') or '')" 2>/dev/null || echo "$r" | cut -c1-300)"
