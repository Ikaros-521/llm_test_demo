import requests
import json

url = "https://open.bigmodel.cn/api/paas/v4/chat/completions"

payload = json.dumps({
   "model": "glm-4.1v-thinking-flash",
   "messages": [
      {
         "role": "user",
         "content": [
            {
               "type": "text",
               "text": "这个图片的内容是什么"
            },
            {
               "type": "image_url",
               "image_url": {
                  "url": "https://pics3.baidu.com/feed/b03533fa828ba61e97503dad97864b05314e593c.jpeg@f_auto?token=ec2b87a7c697aadaf179eaa92eff0dc5"
               }
            }
         ]
      }
   ]
})
headers = {
   'Content-Type': 'application/json',
   'Authorization': 'Bearer 111f2720f111111193211615c2b0fb11.1110I11Dz6l11ZIh'
}

response = requests.request("POST", url, headers=headers, data=payload)

print(response.text)
