#include "sonic.h"
#include <algorithm>
#include <array>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
int main(int argc,char**argv){
 if(argc!=4){std::cerr<<"Usage: eva_sonic_cli weights.eva input.f32 output_prefix\n";return 1;}
 void* e=eva_create(argv[1]);if(!e){std::cerr<<"Invalid or missing model\n";return 2;}
 std::ifstream in(argv[2],std::ios::binary|std::ios::ate);if(!in||in.tellg()<0||in.tellg()%8!=0){eva_destroy(e);return 3;}
 const long long frames=static_cast<long long>(in.tellg())/8;in.seekg(0);
 const std::array<std::string,7> names={"vocals","drums","bass","guitar","piano","other","instrumental"};std::array<std::ofstream,7> files;
 for(int s=0;s<7;s++){files[s].open(std::string(argv[3])+"_"+names[s]+".f32",std::ios::binary);if(!files[s]){eva_destroy(e);return 4;}}
 std::array<float,512> block{};std::array<float,3072> out{};long long remaining=frames,emitted=0;int skip=768;
 while(emitted<frames){block.fill(0);int n=static_cast<int>(std::min(remaining,256LL));if(n){in.read(reinterpret_cast<char*>(block.data()),n*8);if(!in){eva_destroy(e);return 5;}remaining-=n;}
 if(eva_process(e,block.data(),out.data())){eva_destroy(e);return 6;}
 for(int i=0;i<256 && emitted<frames;i++){if(skip){--skip;continue;}float mix[2]={};for(int s=0;s<6;s++){const float* p=out.data()+i*12+s*2;files[s].write(reinterpret_cast<const char*>(p),8);if(s){mix[0]+=p[0];mix[1]+=p[1];}}files[6].write(reinterpret_cast<char*>(mix),8);emitted++;}}
 eva_destroy(e);for(auto& f:files)if(!f)return 7;return 0;
}
