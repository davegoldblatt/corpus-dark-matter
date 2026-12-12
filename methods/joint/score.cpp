// Exact one-city grid update of normalized directed shares.
// by_origin[j] = K(current location j, candidate)
// by_dest[j] = K(candidate, current location j)
#include <algorithm>
#include <array>
#include <cstddef>
extern "C" void joint_scan(int n, int m, int target,
                           const double **by_origin, const double **by_dest,
                           const double *a, const double *y,
                           const double *W, double *score) {
  constexpr int tile = 512;
  // Terms independent of the hypothetical cell. Zero excludes the moving row.
  std::array<double,25> base{}, square{}, cross{};
  double constant=0;
  for(int i=0;i<n;++i) {
    for(int j=0;j<n;++j) {
      const double w=(i==target ? 0 : W[i*n+j]);
      base[j]+=w;
      square[j]+=w*w;
      cross[j]+=w*y[i*n+j];
      constant+=y[i*n+j]*y[i*n+j];
    }
  }
  for(int off=0;off<m;off+=tile) {
    const int k=std::min(tile,m-off);
    std::array<double,tile> zin{}, sqin{}, dotin{}, sout{};
    for(int j=0;j<n;++j) {
      if (j==target) continue;
      const auto *in=by_origin[j]+off;
      const auto *out=by_dest[j]+off;
      const double fij=y[j*n+target], fji=y[target*n+j];
      for(int p=0;p<k;++p) {
        // Changes in share denominators at all destinations except target.
        double w=out[p]*a[target], inv=1./(w+base[j]);
        sout[p] += ((square[j]+w*w)*inv-2.*(cross[j]+w*fji))*inv;
        // At destination target, each inflowing weight changes.
        double v=in[p]*a[j];
        zin[p]+=v;
        sqin[p]+=v*v;
        dotin[p]+=v*fij;
      }
    }
    for(int p=0;p<k;++p) {
      double inv=1./zin[p];
      score[off+p]=constant+sout[p]+(sqin[p]*inv-2.*dotin[p])*inv;
    }
  }
}
