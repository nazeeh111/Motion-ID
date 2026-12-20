/* C99 equivalents of plant.py. Inputs are fixed-size validated float64 buffers. */
#include <math.h>
#include <stddef.h>
#define DT 0.005
#define HISTORY 8
#define STATE 12

static inline double clip(double x, double hi) {
    return fmax(-hi, fmin(hi,x));
}

static inline int step(const double *p, double inertia, double gravity,
                       double kp, double volts, double goal, int on,
                       double *q, double *v) {
    double J = inertia + p[3];
    double duty = clip((goal-*q)*kp*p[1]/p[0],1.);
    double motor = on ? p[0]*(volts/12.)*duty-p[2]*(*v) : 0.;
    if (p[9] > 0.) motor = clip(motor,p[9]);
    double bias = -gravity*sin(*q+p[7]);
    double net = motor+bias;
    double budget = p[4]+p[6]*fabs(motor-bias)+p[5]*fabs(*v);
    net -= clip(J*(*v)/DT+net,budget);
    *v += DT*net/J;
    *q += DT*(*v);
    return fabs(*v)<100. && isfinite(*q);
}

/* The state of the prediction is initialized exactly once per recording.
 * The only read of q_measured before advancing is its value at index 0. */
double evaluate(const double *p, const double *rows, size_t count, size_t stride,
                double *metrics, double *positions) {
    double d=p[8]/DT;
    int lag=(int)d;
    double f=d-lag, total=0.;
    for (size_t j=0;j<count;j++) {
        const double *row=rows+j*stride;
        int n=(int)row[0];
        if (n<2 || 5+3*(size_t)n>stride) return INFINITY;
        const double *goal=row+5, *on=goal+n, *y=on+n;
        double *r=positions+j*stride;
        double q=y[0],v=0.,mae=0.,last=0.,e=0.;
        r[0]=q;
        for (int i=0;i<n-1;i++) {
            int k=i-lag;
            double u=k>0 ? (1.-f)*goal[k]+f*goal[k-1] : goal[0];
            if (!step(p,row[1],row[2],row[3],row[4],u,on[i]!=0.,&q,&v))
                return INFINITY;
            r[i+1]=q;
            e=fabs(q-y[i+1]);
            mae+=e;
            if (i>=n-201) last+=e;
        }
        double *m=metrics+j*3;
        m[0]=mae/(n-1); m[1]=e; m[2]=last/(n<=201 ? n-1 : 200);
        total+=m[0];
    }
    return total/count;
}

/* state = q,v, previous 8 goals, last enable, last radius.
 * One policy action may span several 5 ms controller steps. */
int sample_hold(const double *p, const double *band, int conditional,
                size_t count, size_t ticks, const double *rigs,
                const double *states, const double *goals,
                const unsigned char *enabled, double *output) {
    double d=p[8]/DT;
    int lag=(int)d;
    if (lag<0 || lag>HISTORY) return 0;
    double f=d-lag;
    for (size_t j=0;j<count;j++) {
        const double *s=states+j*STATE, *rig=rigs+4*j;
        double *dest=output+j*STATE;
        double u=goals[j],q=s[0],v=s[1];
        if (!(fabs(u)<=3.141592653589793)) return 0;
        for (size_t i=0;i<ticks;i++) {
            int past=lag-(int)i;
            double g=past>0 ? s[1+past] : u;
            if (f>0.) {
                if (past>=HISTORY) return 0;
                g=(1.-f)*g+f*(past>=0 ? s[2+past] : u);
            }
            if (!step(p,rig[0],rig[1],rig[2],rig[3],g,enabled[j],&q,&v)) return 0;
        }
        dest[0]=q; dest[1]=v;
        for (size_t i=0;i<HISTORY;i++)
            dest[i+2]=i<ticks ? u : s[2+i-ticks];
        dest[10]=enabled[j];
        double radius=band[0];
        if (conditional && enabled[j]) {
            double gap=fabs(u-q);
            radius+=band[3]*fmin(2.,fabs(v)/8.)+band[4]*gap+
                band[5]*fmin(1.,fmax(0.,.2*gap*rig[2]-.65))+
                band[6]*fabs(sin(q))*rig[1]/(.5*rig[2]);
            radius*=band[7];
        } else if (conditional) {
            radius=(radius+band[1]+band[2]*fmin(1.,20*rig[0]))*band[8];
        }
        dest[11]=radius;
    }
    return 1;
}
