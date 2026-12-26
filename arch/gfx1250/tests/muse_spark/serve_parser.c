// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <assert.h>
#include <string.h>
typedef uint32_t U;
extern int parse(char*,U,U*,U*);
extern U read_length(char*,U);
extern void output(U);
extern char *reply;
extern uint64_t reply_bytes;
enum { total=1064960 };
static char body[8388608];
static U buf[total+1];
static void test(U n,const char *value,int want,int generate){
    char *p=body;
    p+=sprintf(p,"{\"prompt_token_ids\":[");
    for(U i=0;i<n;i++){*p++='1';*p++=',';}
    p--;
    p+=sprintf(p,"],\"max_tokens\":%s,\"ignore_eos\":true}",value);
    U info[2]={0,0};
    buf[total]=0xfede;
    int rc=parse(body,p-body,buf,info);
    printf("input=%u request=%s rc=%d ",n,value,rc);
    assert(rc==want && buf[total]==0xfede);
    if(!rc){
        U len=atoi(value);
        assert(info[0]==n && info[1]==len && buf[n-1]==1);
        if(generate){
            for(U j=0;j<len;j++)buf[n+j]=202047;
            output(len);
            assert(reply_bytes<1048576 && buf[total]==0xfede);
            printf("bytes=%lu",reply_bytes);
            char fname[64];sprintf(fname,"reply%u.json",len);
            FILE *f=fopen(fname,"wb");
            assert(fwrite(reply,1,reply_bytes,f)==reply_bytes);fclose(f);
        }
    }
    puts("");
}
int main(void){
    setbuf(stdout,NULL);
    test(1048576,"16384",0,1);
    test(1048575,"16385",0,1);
    test(214080,"26571",0,1);
    test(42880,"59903",0,1);
    test(999424,"65536",0,1);
    test(999425,"65536",-4,0);
    test(1048576,"16385",-4,0);
    test(1048577,"1",-3,0);
    test(1,"65537",-2,0);
    test(1,"4294967297",-2,0);
    test(1,"9999999999999999999999999999",-2,0);
    test(1,"0",-2,0);
    char *longhdr="Content-Length: 4294967297\r\n\r\n";
    assert(read_length(longhdr,strlen(longhdr))>=8388608);
    return 0;
}
