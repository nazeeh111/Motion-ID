/* Optional objective accelerator. Same Euler update as model.transition.
 * No native code is needed to load or step an exported model. */
#include <math.h>
#include <stddef.h>

static inline void advance(const double *p, double kp, double inertia,
                           double gravity, double previous, double goal,
                           double enabled, double *angle, double *velocity) {
    const double dt = .005;
    const double dead = .0017453292519943296;
    const double fraction = p[8] / dt;
    double q = *angle, v = *velocity;
    const double error = (1-fraction)*goal + fraction*previous - q;
    const double e = error - fmin(dead, fmax(-dead, error));
    double limit = .99, drag = p[4];
    if (enabled && fabs(v)>3. && (p[12] != 0. || p[13] != 0.)) {
        const double ramp = fmin(1., (fabs(v) - 3.) / 5.);
        limit *= 1. + fmin(.30, fmax(-.10, p[12] * 80. / kp)) * ramp;
        drag *= 1. + fmin(.15, fmax(-.15, p[13] * 80. / kp)) * ramp;
    }
    const double effort = fmin(limit, fmax(-limit,
        e*kp*.001*57.29577951308232*p[2] - p[3]*v));
    const double motor = p[1]*(enabled ? effort-drag*v : -p[11]*p[4]*v);
    const double bias = -gravity*sin(q+p[9]);
    const double budget = p[5] + fabs(p[10]*bias - p[7]*motor) + p[6]*fabs(v);
    const double stop = (inertia+p[0])*v/dt + motor + bias;
    const double tau = motor - fmin(budget, fmax(-budget, stop));
    v += dt*(tau+bias)/(inertia+p[0]);
    q += dt*v;
    *angle = q;
    *velocity = v;
}

void simulate(const double *p, double kp, double inertia, double gravity,
              double q0, const double *commands, const double *enabled,
              size_t count, double *out) {
    double q = q0, v = 0., previous = commands[0];
    out[0] = q;
    for (size_t i=0; i+1<count; ++i) {
        advance(p, kp, inertia, gravity, previous, commands[i], enabled[i], &q, &v);
        previous = commands[i];
        out[i+1] = q;
    }
}

/* Structure-of-arrays PyTorch host interface. One control can span several
 * physical ticks, but the previous goal changes on the first tick. */
int hold(const double *p, const double *rigs, size_t n, size_t ticks,
         const double *q0, const double *v0, const double *prev,
         const double *goal, const unsigned char *on, const double *history,
         double *out, int adaptive) {
    for (size_t i=0; i<n; ++i) {
        const double u=goal[i], kp=rigs[i], flag=on[i];
        double q=q0[i], v=v0[i], previous=prev[i];
        double activity=history[i], demand=history[n+i], peak=0.;
        if (!(fabs(u) <= 3.141592653589793)) return 0;
        for (size_t j=0; j<ticks; ++j) {
            double old_v=v;
            advance(p, kp, rigs[n+i], rigs[2*n+i], previous, u, flag, &q, &v);
            previous=u;
            if (adaptive) {
                double proxy=flag ? fabs(u-q)*kp*.057295779513082325 : 0.;
                activity=.95*activity+.05*fmin(fabs(v-old_v)/1.5,1.5);
                demand=.95*demand+.05*fmin(proxy,1.5);
                peak=fmin(1.,fmax(0.,proxy-.6));
            }
        }
        if (!isfinite(q) || !isfinite(v)) return 0;
        out[i]=q;
        out[n+i]=v;
        out[2*n+i]=u;
        if (adaptive) {
            out[3*n+i]=activity;
            out[4*n+i]=demand;
            out[5*n+i]=flag;
            out[6*n+i]=!flag ? rigs[9*n+i] : rigs[3*n+i]+rigs[4*n+i]*fmin(fabs(v)/8.,2.)
                       +rigs[5*n+i]*fmin(fabs(u-q)*4.,1.)+rigs[6*n+i]*peak
                       +rigs[7*n+i]*activity+rigs[8*n+i]*demand;
        }
    }
    return 1;
}

/* A single call per parameter vector avoids crossing the Python boundary at
 * every episode. Each row begins with kp, inertia, gravity and sample count.
 * The remaining values are zero-padded command, enable, and angle channels. */
double objective(const double *p, const double *rows, size_t count, size_t width,
                 double *scratch) {
    double score = 0.;
    for (size_t i=0; i<count; ++i) {
        const double *row = rows + i*(4 + 3*width);
        const size_t n = (size_t)row[3];
        const double *u = row + 4;
        const double *flags = u + width;
        const double *labels = flags + width;
        simulate(p, row[0], row[1], row[2], labels[0], u, flags, n, scratch);
        double error = 0.;
        for (size_t j=1; j<n; ++j) error += fabs(scratch[j]-labels[j]);
        score += error/(n-1);
    }
    return score/count;
}
