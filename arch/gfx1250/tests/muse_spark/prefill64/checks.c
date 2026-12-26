// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <unistd.h>
#include <sys/wait.h>
typedef uint32_t u;
typedef uint64_t q;
typedef struct {u off,pos,slot,len;} Tile;
typedef struct {q l[2];Tile t[576];q r[2];} List;
typedef struct {u id,grid,wg,lds;union {q a[14];u i[28];};} Packet;
extern q cb_partition_s3(Tile*,Tile*,Tile*,u,u,q);
extern q cb_s3_plan;
extern u test_issue(u,u,u,u),cb_max_seq_pos,cb_s3_mode,argcalls;
extern Packet packets[4];
extern void s3_env(char **);
static u rng=4568973, accepted, mixed, cases, issues;
static u rnd(u n){rng=rng*1664525+1013904223;return (rng>>1)%n;}
static List input,edge,body;
static Tile ae[576],ab[576];
static void canary(List *l){
    assert(l->l[0]==0xababababababababull && l->r[0]==l->l[0] && l->l[1]==l->l[0] && l->r[1]==l->l[0]);
}
static void dispatch(u m,u n,u dec,u b,u e){
    for(u mode=0;mode<3;mode++) for(u full=0;full<=1;full++){
        cb_s3_mode=mode;
        cb_s3_plan=mode?(((q)b<<32)|e):0;
        u max=0;
        for(u i=0;i<n;i++) if(input.t[i].pos>max) max=input.t[i].pos;
        cb_max_seq_pos=max;
        u len=max+8;
        if(!full&&len>2048)len=2048;
        u longq=full&&len>=8192, single=n==1&&len>=1536;
        u target=longq?1024:256, cap=longq?64:single?16:4, d=single?64:128;
        u splits=1;
        for(u k=2;k<=cap && len>=256 && (k-1)*d<len && (k-1)*n*4<target && k*m<=12288;k*=2)splits=k;
        if(mode&&full&&b)splits=2;
        u use=mode==1&&full&&b;
        u stages=1+(use&&e!=0);
        u got=test_issue(m,n,full,rnd(4)); if(got!=splits){fprintf(stderr,"m=%u n=%u dec=%u max=%u full=%u mode=%u expect=%u got=%u b=%u e=%u\n",m,n,dec,max,full,mode,splits,got,b,e);abort();}
        assert(argcalls==stages+(splits!=1));
        for(u j=0;j<stages;j++){
            Packet p=packets[j];
            u s3=use&&j==0;
            u count=use?(s3?b:e):n;
            assert(p.id==(s3?93:64));
            assert(p.wg==(s3?512:256)&&p.lds==(s3?9728:17408));
            assert(p.grid==count*4*splits*p.wg);
            assert(p.a[0]==(splits>1?11:33)&&p.a[1]==44);
            assert(p.a[4]==(splits>1?11+96*1024*1024:22));
            assert(p.i[10]==66560&&p.i[11]==count&&p.i[12]==full&&p.i[13]==32&&p.i[14]==4);
            assert(p.i[16]==m && p.i[17]==(splits>1?splits:0));
            assert(p.a[9]==(full?101:102)&&p.a[10]==0x10000000+(use?(s3?0x25000:0x22000):0xc000));
            if(j)for(int z=0;z<28;z++)if(z!=11&&z!=20&&z!=21)assert(p.i[z]==packets[0].i[z]);
        }
        if(splits>1){
            Packet p=packets[stages];
            assert(p.id==50&&p.grid==m*32*32&&p.lds==0&&p.wg==32);
            assert(p.a[0]==33&&p.a[1]==11&&p.a[2]==11+96*1024*1024&&p.a[3]==22);
            assert(p.i[8]==m*32&&p.i[9]==splits);
        }
        issues++;
    }
}
static void verify(u m,u n,u dec){
    u e=0,b=0;
    for(u i=0;i<n;){
        Tile a=input.t[i];
        int good=i>=dec && a.pos%64==0 && a.pos>=16384 && i+8<=n;
        for(int j=0;good&&j<8;j++){
            Tile t=input.t[i+j];
            good=t.len==8 && t.slot==a.slot && t.pos==a.pos+8*j && t.off==a.off+8*j;
        }
        if(good){memcpy(ab+b*8,input.t+i,128);b++;i+=8;}
        else ae[e++]=input.t[i++];
    }
    if(b<12||m<1024)b=e=0;
    cb_s3_plan=cb_partition_s3(input.t,edge.t,body.t,n,m,dec);
    assert(cb_s3_plan==(((q)b<<32)|e));
    if(b){
        assert(!memcmp(ab,body.t,b*128)&&!memcmp(ae,edge.t,e*16));
        assert(e+8*b==n);
        accepted++;
        mixed+=!!dec;
    }
    canary(&input);canary(&body);canary(&edge);
    dispatch(m,n,dec,b,e);
    cases++;
}
int main(void){
    memset(&input,0xab,sizeof input);edge=body=input;
    char *vars[]={"PLASM_S3X=2","a","PLASM_S3=1",NULL};
    s3_env(vars);assert(cb_s3_mode==1);
    for(u i=0;i<5;i++){
        char *bad[]={"PLASM_S3=","PLASM_S3=02","PLASM_S3=3","PLASM_S3=-1","PLASM_S3=1"};
        vars[0]=bad[i];
        pid_t pid=fork();assert(pid>=0);
        if(!pid){s3_env(vars);_exit(1);}
        int st;waitpid(pid,&st,0);assert(WIFEXITED(st)&&WEXITSTATUS(st)==64);
    }
    for(u i=0;i<60000;i++){
        u c=1+rnd(64),dec=rnd(c),m=1+rnd(4096);
        if(i<4096){m=i+1;dec=0;c=1;}
        if(i>=4096&&i<8192){m=i-4095;dec=1;c=2;}
        if(i%5==0&&i>=8192)m=1024;
        if(i%7==0&&i>=8192)m=4096;
        if(m<c)c=1,dec=0;
        u off=0,n=0;
        for(u j=0;j<c;j++){
            u room=m-off-(c-j-1),limit=room<8?room:8;
            u len=j+1==c?room:j<dec?1+rnd(limit):1+rnd(room);
            u pos=16384+64*rnd(14000);
            if(i>8192&&rnd(4)==0)pos=rnd(25000);
            if(i>8192&&rnd(4)==0)pos+=8*rnd(8);
            for(u k=0;k<len;k+=8){
                assert(n<576);
                input.t[n++]=(Tile){off+k,pos+k,(j+63)%64,len-k<8?len-k:8};
            }
            off+=len;
        }
        if(i>=8192&&rnd(4)==0)input.t[rnd(n)].slot^=1;
        if(i>=8192&&rnd(4)==0)input.t[rnd(n)].pos+=8;
        verify(m,n,dec);
    }
    for(u i=0;i<576;i++)input.t[i]=(Tile){i<64?i:64+(i-64)*8,16384+i*8,i%64,i<64?1:8};
    assert(!cb_partition_s3(input.t,edge.t,body.t,576,4096,64));
    assert(!cb_partition_s3(NULL,NULL,NULL,577,4096,0));
    assert(!cb_partition_s3(NULL,NULL,NULL,100,4097,0));
    assert(!cb_partition_s3(NULL,NULL,NULL,100,4096,101));
    canary(&edge);canary(&body);
    printf("PASS batches %u eligible %u mixed %u dispatches %u\n",cases,accepted,mixed,issues);
}
