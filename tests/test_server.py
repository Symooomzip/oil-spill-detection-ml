"""Checks the AWS model server: python -m unittest discover tests"""
import base64
import gzip
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deploy" / "aws"))
import server  # noqa: E402

SITE = server.ORIGINS[0]
PHOTO = bytes(server.SIDE * server.SIDE * 3)


def call(method="POST", body=PHOTO, model="UMamba", origin=SITE, ip="1.1.1.1"):
    return server.handler({
        "requestContext": {"http": {"method": method, "sourceIp": ip}}, "headers": {"origin": origin},
        "queryStringParameters": {"model": model}, "isBase64Encoded": True, "body": base64.b64encode(body).decode()})


class ServerTest(unittest.TestCase):
    def test_a_photo_returns_one_byte_per_pixel(self):
        answer = call()
        self.assertEqual(answer["statusCode"], 200)
        self.assertEqual(len(gzip.decompress(base64.b64decode(answer["body"]))), server.SIDE ** 2)

    def test_waking_up_lists_the_models(self):
        self.assertIn(b"UMamba", base64.b64decode(call("GET")["body"]))

    def test_bad_requests_are_refused(self):
        self.assertEqual(call(origin="https://elsewhere.test")["statusCode"], 403)
        self.assertEqual(call(origin=None)["statusCode"], 403)
        self.assertEqual(call(model="../server")["statusCode"], 404)
        self.assertEqual(call(body=b"too short")["statusCode"], 400)
        self.assertEqual(call("DELETE")["statusCode"], 405)

    def test_one_visitor_cannot_send_endless_photos(self):
        codes = [call(body=b"", ip="2.2.2.2")["statusCode"] for _ in range(server.PER_IP_PER_HOUR + 1)]
        self.assertEqual((codes[0], codes[-1]), (400, 429))


if __name__ == "__main__":
    unittest.main()
