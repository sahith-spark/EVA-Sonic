#include "sonic.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <vector>
namespace {
constexpr int N=1024,H=256,F=N/2+1,D=3*F,K=96,S=6,O=S*F;
using C=std::complex<float>;
using Spectrum=std::array<C,N>;
constexpr float PI=3.14159265358979323846f;
void fft(Spectrum& a,bool inverse){
 for(int i=1,j=0;i<N;i++){int bit=N>>1;for(;j&bit;bit>>=1)j^=bit;j^=bit;if(i<j)std::swap(a[i],a[j]);}
 for(int len=2;len<=N;len*=2){float angle=(inverse?2:-2)*PI/len;C wlen(std::cos(angle),std::sin(angle));for(int i=0;i<N;i+=len){C w(1,0);for(int j=0;j<len/2;j++){C u=a[i+j],v=a[i+j+len/2]*w;a[i+j]=u+v;a[i+j+len/2]=u-v;w*=wlen;}}}
 if(inverse)for(auto& x:a)x/=N;
}
struct Dense{
 int in,out;std::vector<float>w,b;
 Dense(int i,int o):in(i),out(o),w(i*o),b(o){}
 void load(std::ifstream& f){f.read(reinterpret_cast<char*>(w.data()),w.size()*4);f.read(reinterpret_cast<char*>(b.data()),b.size()*4);if(!f)throw std::runtime_error("truncated weights");for(float x:w)if(!std::isfinite(x))throw std::runtime_error("bad weights");for(float x:b)if(!std::isfinite(x))throw std::runtime_error("bad biases");}
 void run(const float*x,float*y,bool relu)const{for(int o=0;o<out;o++){const float* p=w.data()+o*in;float z=b[o];for(int i=0;i<in;i++)z+=p[i]*x[i];y[o]=relu?std::max(0.f,z):z;}}
};
struct Engine{
 Dense a{D,K},b{K,K},c{K,O};
 std::array<float,N>win{};std::array<std::array<float,N>,2>input{};
 std::array<std::array<std::array<float,N>,2>,S>ola{};
 std::array<float,N>norm{};std::array<float,F>prev{};
 std::array<float,D>x{};std::array<float,K>y{},z{};std::array<float,O>logits{};
 std::array<Spectrum,2>spec{};Spectrum tmp{};
 explicit Engine(const char* path){std::ifstream f(path,std::ios::binary);char magic[8]{};f.read(magic,8);const std::array<char,8> expected={'E','V','A','S','O','N','1','\0'};if(!f||!std::equal(expected.begin(),expected.end(),magic))throw std::runtime_error("invalid model");a.load(f);b.load(f);c.load(f);if(f.peek()!=EOF)throw std::runtime_error("unexpected model size");for(int i=0;i<N;i++)win[i]=std::sqrt(std::max(0.f,0.5f-0.5f*std::cos(2*PI*i/N)));}
 void reset(){input={};ola={};norm={};prev={};}
 void process(const float* in,float* out){
  for(int ch=0;ch<2;ch++){auto& p=input[ch];std::move(p.begin()+H,p.end(),p.begin());for(int i=0;i<H;i++)p[N-H+i]=in[2*i+ch];for(int i=0;i<N;i++)spec[ch][i]=C(p[i]*win[i],0);fft(spec[ch],false);}
  for(int f=0;f<F;f++){x[f]=std::log1p(std::abs(spec[0][f]));x[F+f]=std::log1p(std::abs(spec[1][f]));x[2*F+f]=prev[f];prev[f]=0.5f*(x[f]+x[F+f]);}
  a.run(x.data(),y.data(),true);b.run(y.data(),z.data(),true);c.run(z.data(),logits.data(),false);
  for(int f=0;f<F;f++){float m=logits[f];for(int s=1;s<S;s++)m=std::max(m,logits[s*F+f]);float sum=0;for(int s=0;s<S;s++){auto& v=logits[s*F+f];v=std::exp(v-m);sum+=v;}for(int s=0;s<S;s++)logits[s*F+f]/=sum;}
  for(int s=0;s<S;s++)for(int ch=0;ch<2;ch++){for(int f=0;f<F;f++)tmp[f]=spec[ch][f]*logits[s*F+f];for(int f=1;f<N/2;f++)tmp[N-f]=std::conj(tmp[f]);fft(tmp,true);for(int i=0;i<N;i++)ola[s][ch][i]+=tmp[i].real()*win[i];}
  for(int i=0;i<N;i++)norm[i]+=win[i]*win[i];
  for(int i=0;i<H;i++)for(int s=0;s<S;s++)for(int ch=0;ch<2;ch++)out[i*S*2+s*2+ch]=norm[i]>1e-7f?ola[s][ch][i]/norm[i]:0.f;
  for(auto& stem:ola)for(auto& p:stem){std::move(p.begin()+H,p.end(),p.begin());std::fill(p.end()-H,p.end(),0.f);}std::move(norm.begin()+H,norm.end(),norm.begin());std::fill(norm.end()-H,norm.end(),0.f);
 }
};
}
extern "C" void* eva_create(const char* p){try{return p?new Engine(p):nullptr;}catch(...){return nullptr;}}
extern "C" int eva_process(void* p,const float* in,float* out){if(!p||!in||!out)return -1;static_cast<Engine*>(p)->process(in,out);return 0;}
extern "C" void eva_reset(void* p){if(p)static_cast<Engine*>(p)->reset();}
extern "C" void eva_destroy(void* p){delete static_cast<Engine*>(p);}
