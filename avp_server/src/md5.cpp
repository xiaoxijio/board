#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "platform_utils.h"
#define LEFTROTATE(x, c) (((x) << (c)) | ((x) >> (32 - (c))))

// 初始化常量
static unsigned int s[64] = {
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
    5,  9, 14, 20, 5,  9, 14, 20, 5,  9, 14, 20, 5,  9, 14, 20,
    4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
    6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21
};

static unsigned int k[64] = {
    0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee,
    0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
    0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be,
    0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
    0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa,
    0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
    0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed,
    0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
    0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c,
    0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
    0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05,
    0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
    0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039,
    0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
    0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1,
    0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391
};

// 计算 MD5 哈希
void md5(const unsigned char *initial_msg, size_t initial_len, unsigned char *digest) {
    unsigned int h0 = 0x67452301U;
    unsigned int h1 = 0xefcdab89U;
    unsigned int h2 = 0x98badcfeU;
    unsigned int h3 = 0x10325476U;

    size_t new_len;
    for (new_len = initial_len + 1U; new_len % (512 / 8U) != 448 / 8U; new_len++);

    unsigned char *msg = NULL;
    sample_avp_npu_malloc((void **)&msg, new_len + 8U);
    memset(msg, 0, new_len + 8U);
    memcpy(msg, initial_msg, initial_len);
    msg[initial_len] = 0x80U;
    for (size_t i = initial_len + 1U; i < new_len; i++) {
        msg[i] = 0U;
    }

    const unsigned int bits_len = 8U * initial_len;
    memcpy(msg + new_len, &bits_len, 4U);

    for (size_t offset = 0U; offset < new_len; offset += (512 / 8U)) {
        unsigned int *w = (unsigned int *)(msg + offset);

        unsigned int a = h0;
        unsigned int b = h1;
        unsigned int c = h2;
        unsigned int d = h3;

        for (int i = 0; i < 64; i++) {
            unsigned int f, g;

            if (i < 16) {
                f = (b & c) | ((~b) & d);
                g = i;
            } else if (i < 32) {
                f = (d & b) | ((~d) & c);
                g = (5 * i + 1) % 16;
            } else if (i < 48) {
                f = b ^ c ^ d;
                g = (3 * i + 5) % 16;
            } else {
                f = c ^ (b | (~d));
                g = (7 * i) % 16;
            }

            const unsigned int temp = d;
            d = c;
            c = b;
            b = b + LEFTROTATE((a + f + k[i] + w[g]), s[i]);
            a = temp;
        }

        h0 += a;
        h1 += b;
        h2 += c;
        h3 += d;
    }

    sample_avp_npu_free(msg);

    unsigned char *p = (unsigned char *)&h0;
    for (int i = 0; i < 4; i++) {
        digest[i] = p[i];
    }
    p = (unsigned char *)&h1;
    for (int i = 0; i < 4; i++) {
        digest[i + 4] = p[i];
    }
    p = (unsigned char *)&h2;
    for (int i = 0; i < 4; i++) {
        digest[i + 8] = p[i];
    }
    p = (unsigned char *)&h3;
    for (int i = 0; i < 4; i++) {
        digest[i + 12] = p[i];
    }
}

// 将 MD5 结果转换为十六进制字符串
void md5_to_hex_string(const unsigned char *md5_result, char *hex_string) {
    for (int i = 0; i < 16; i++) {
        sprintf(&hex_string[i * 2], "%02x", (unsigned int)md5_result[i]);
    }
    hex_string[32] = '\0';
}

void calc_md5(char md5Hex[33], const char* buf, int bufLen) {
    unsigned char digest[16];
    md5((const unsigned char *)buf, bufLen, digest);
    md5_to_hex_string(digest, md5Hex);
}
