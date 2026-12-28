// Exhaustive bounds for an isolated digit and for a shifted remainder.
// C++17, standard library only. Select one test or run all; see docs/lower-bounds.md.
// The relaxation retains earlier values and allows free changes of sign.
// See the proof notes for the costs of copies and constant numerators.
#include <algorithm>
#include <cstdlib>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {
using std::min;
using std::max;
constexpr int L = 1727;
constexpr int depth = 5;
struct Range {
    int lo, hi;
    bool empty() const { return lo > hi; }
    int width() const { return hi - lo; }
};
Range product(Range a, Range b) {
    int s = a.lo*b.lo, t = a.lo*b.hi, u = a.hi*b.lo, v = a.hi*b.hi;
    return {min(min(s,t),min(u,v)), max(max(s,t),max(u,v))};
}
Range quotient(Range a, Range b) {
    // C++ integer division truncates toward zero. Discard a zero divisor.
    if (b.lo == 0 && b.hi == 0) return {1,0};
    if (b.lo < 0 && b.hi > 0) {
        int m = max(-a.lo, a.hi);
        return {-m,m};
    }
    if (b.hi <= 0) {
        a = {-a.hi,-a.lo};
        b = {-b.hi,-b.lo};
    }
    b.lo = max(b.lo,1);
    return {a.lo/(a.lo >= 0 ? b.hi : b.lo), a.hi/(a.hi >= 0 ? b.lo : b.hi)};
}

struct Row {
    int r, k, y;
};
std::vector<Row> rows(bool first) {
    // The order only affects pruning. Every surviving point sees all 99 cases.
    std::vector<int> order{3,1,2,17,37,99,35,4,6,26,8,11,24,81,93,16,80,64,46,15};
    if (first) order={3,4,80,81,15,16,1,99,9,8,2,24,25,35,37,17,6,26,11,64,46};
    for (int x=1; x<=99; ++x)
        if (std::find(order.begin(),order.end(),x) == order.end()) order.push_back(x);
    std::vector<Row> data;
    for (int x : order) {
        int d=10;
        while ((d+1)*(d+1) <= 100*x) ++d;
        int k=d/10;
        data.push_back({x-k*k,k,d%10});
    }
    return data;
}

// Three unary operations and one final binary operation split between
// two independent chains. At least one operand costs at most one operation.
// For division, even an arbitrary table on the other axis will not suffice.
void separable_case(int shift, const std::vector<Row>& data) {
    for (int axis=0; axis<3; ++axis) {
        for (char op : std::string("amd")) {
            for (int c = op=='a' ? -2*L : 2; c <= (op=='a' ? 2*L : L); ++c) {
                for (int as_denominator : {0,1}) {
                    std::array<Range,19> other;
                    other.fill({as_denominator ? 0 : 1,L});
                    bool feasible=true;
                    for (auto [r,k,y] : data) {
                        int w = axis==0 ? r+shift : axis==1 ? k : k*k;
                        int v = std::abs(op=='a' ? w+c : op=='m' ? w*c : w/c);
                        auto &z = other[axis==0 ? k : r];
                        if (v>L || (as_denominator && v==0)) { feasible=false; break; }
                        if (as_denominator) {
                            z.lo=max(z.lo,y*v);
                            z.hi=min(z.hi,(y+1)*v-1);
                        } else {
                            z.lo=max(z.lo,v/(y+1)+1);
                            if (y) z.hi=min(z.hi,v/y);
                        }
                        if (z.empty()) { feasible=false; break; }
                    }
                    if (feasible) throw std::runtime_error("separable quotient not excluded");
                }
            }
        }
    }
}

struct Operation {
    char op;
    int a,b;
};
enum class Task {
    whole, tenth, tail, sum, difference, scaled, aux_k, aux_y, pair_k, pair_y
};

class Search {
    const Task task;
    const int shift;
    const bool first;  // true if the only starting value is x
    const bool prefix;
    const bool auxiliary;  // eliminate the last intermediate P
    const bool paired;     // two independent binary outputs
    const int inputs;
    const std::vector<Row> data;
    std::string mask;
    int n=0;
    std::array<Operation,depth> ops{};
    std::array<Range,depth> constants{};
    std::array<int,depth> unknown{};
    int count=0;
    std::uint64_t forms=0, boxes=0;

    Range goal(const Row& row,int sign)const {
        int k=row.k, y=row.y;
        Range t;
        if(task==Task::whole)t={k,k};
        else if(task==Task::sum)t={k+y,k+y};
        else if(task==Task::difference)t={k-y,k-y};
        else if(task==Task::scaled)t={y ? y*k : 1-k,(y+1)*k-1};
        else t={y,y};
        if(sign<0)t={-t.hi,-t.lo};
        return t;
    }

    static bool project(char op, Range a, Range result, Range& c) {
        if (op=='a') {
            c.lo=max(c.lo,result.lo-a.hi);
            c.hi=min(c.hi,result.hi-a.lo);
        } else {
            if (result.hi<0) {
                result={-result.hi,-result.lo};
                a={-a.hi,-a.lo};
            }
            if(op=='r') {
                if(result.lo>0) {
                    c.lo=max(c.lo,max(1,a.lo)*result.lo);
                    c.hi=min(c.hi,a.hi*(result.hi+1)-1);
                } else {
                    c.hi=min(c.hi,max(-a.lo*(1-result.lo),a.hi*(1+result.hi))-1);
                }
            } else {
                c.lo=max(c.lo,a.lo/(result.hi+1)+1);
                if(result.lo>0)c.hi=min(c.hi,a.hi/result.lo);
                else c.lo=max(c.lo,-a.hi/(1-result.lo)+1);
            }
        }
        return !c.empty();
    }

    // In the independent-output case, the first result t combines P and Q.
    // The last one z only uses P for aux_k/aux_y. Eliminate P and retain an
    // interval for the unknown shift or divisor. The sign of Q is free.
    enum class End { add_div, sub_div, div_add, div_sub, div_div };
    static constexpr End endings[] = {End::add_div, End::sub_div, End::div_add,
                                      End::div_sub, End::div_div};
    End ending=End::add_div;
    Range interval() const {
        if (ending==End::div_add) return {0,L};
        if (ending==End::div_sub) return {10,L};
        return {2,L/9}; // z reaches 9
    }
    bool image(Row row, int sign, Range q, Range &last) const {
        if (sign<0) q={-q.hi,-q.lo};
        int t=task==Task::aux_k ? row.y : row.k;
        int z=task==Task::aux_k ? row.k : row.y;
        if (ending==End::add_div || ending==End::sub_div) {
            // P=Q +/- t and z=P/d.
            int delta=ending==End::add_div ? t : -t;
            Range p={max(-L,q.lo+delta),min(L,q.hi+delta)};
            return !p.empty() && project('d',p,{z,z},last);
        }
        int m=max(0,max(q.lo,-q.hi)); // smallest attainable |Q|
        if (ending==End::div_add || ending==End::div_sub) {
            // t=Q/|P| with |P|=w+e. A zero in the original divisor is illegal.
            int e=ending==End::div_add ? z : -z;
            last.lo=max(last.lo,1-e);
            last.hi=min(last.hi,L-e);
            if (!t) last.lo=max(last.lo,m+1-e);
            else {
                last.lo=max(last.lo,q.lo/(t+1)+1-e);
                last.hi=min(last.hi,q.hi/t-e);
            }
            return !last.empty();
        }
        // t=Q/P and z=P/d. When z=0 either sign of P is allowed.
        if (!t) {
            last.lo=max(last.lo,(m+1)/(z+1)+1);
            return !last.empty();
        }
        if (!z) q={m,max(q.hi,-q.lo)};
        Range p={max(1,q.lo/(t+1)+1),q.hi/t};
        return !p.empty() && project('d',p,{z,z},last);
    }
    // Cover (x+a)*m+b by its slope and value at x=1. For (x+a)/d+b
    // use the looser envelope 0 <= Q(x)-Q(1) <= ceil((x-1)/2).
    void envelopes() {
        for (int base=-L; base<=L; ++base) {
            for (int slope=0; slope<=2*L/98; ++slope) {
                if (base+98*slope>L) break;
                for (End e : endings) for (int sign : {1,-1}) {
                    ending=e;
                    Range c=interval();
                    bool ok=true;
                    for (Row row : data) {
                        int x=row.k*row.k+row.r;
                        int v=base+(x-1)*slope;
                        Range q=slope==0 ? Range{base,min(L,base+x/2)} : Range{v,v};
                        if (!image(row,sign,q,c)) { ok=false; break; }
                    }
                    if (ok) throw std::runtime_error("auxiliary envelope failed");
                }
            }
        }
    }

    // Independent binary outputs use P (node 3) and two distinct older nodes.
    // The first write has to preserve P. ':' denotes the reversed quotient.
    struct Binary {
        int other=0, sign=1;
        char op='+';
        bool accepts(Range p, Range q, int value) const {
            Range t;
            switch (op) {
                case '+': t={p.lo+q.lo,p.hi+q.hi}; break;
                case '-': t={p.lo-q.hi,p.hi-q.lo}; break;
                case '*': t=product(p,q); break;
                case '/': t=quotient(q,p); break;
                default: t=quotient(p,q); break;
            }
            return t.lo<=sign*value && sign*value<=t.hi;
        }
    };
    Binary first_op, second_op;
    void test_pairs() {
        for (int q=0; q<3; ++q) for (int h=0; h<3; ++h) if (q!=h) {
            for (char a : std::string("+-*/")) for (char b : std::string("+-*/:")) {
                for (int s : {1,-1}) for (int u : {1,-1}) {
                    first_op={q,s,a};
                    second_op={h,u,b};
                    ++forms;
                    split(1);
                }
            }
        }
    }

    bool possible(Row row, int sign, Range& last) const {
        Range v[3+depth];
        int value=first ? row.k*row.k+row.r : row.r+shift;
        Range target=goal(row,sign);
        v[0]={value,value};
        v[1]={row.k,row.k};
        v[2]={row.k*row.k,row.k*row.k};
        for (int i=0; i<n; ++i) {
            auto [op,left,right]=ops[i];
            Range a=v[left], b=v[right], c=constants[i], d;
            // When the last constant can be projected out exactly, intersect
            // all necessary intervals for it instead of splitting that axis.
            if (!auxiliary && !paired && i==n-1 && (op=='a' || op=='d' || op=='r')) {
                return project(op,a,target,last);
            }
            if (!auxiliary && !paired && i==n-1 && op=='*' && (target.lo>0 || target.hi<0)) {
                int cap=max(target.hi,-target.lo);
                if (a.lo>cap || a.hi< -cap || b.lo>cap || b.hi< -cap) return false;
            }
            switch (op) {
                case '+': d={a.lo+b.lo,a.hi+b.hi}; break;
                case '-': d={a.lo-b.hi,a.hi-b.lo}; break;
                case '*': d=product(a,b); break;
                case '/': d=quotient(a,b); break;
                case 'a': d={a.lo+c.lo,a.hi+c.hi}; break;
                case 'm': d=product(a,c); break;
                case 'd': d=quotient(a,c); break;
                case 'r': d=quotient(c,a); break;
                default: throw std::logic_error("unknown operation");
            }
            d={max(-L,d.lo),min(L,d.hi)};
            if (d.empty()) return false;
            v[inputs+i]=d;
        }
        if (auxiliary) return image(row,sign,v[n],last);
        if (paired) {
            int t=task==Task::pair_k ? row.y : row.k;
            int z=task==Task::pair_k ? row.k : row.y;
            return first_op.accepts(v[n],v[first_op.other],t)
                && second_op.accepts(v[n],v[second_op.other],z);
        }
        Range out=v[inputs+n-1];
        return out.lo<=target.hi && target.lo<=out.hi;
    }

    void split(int sign) {
        ++boxes;
        int which=-1, largest=0;
        for (int j=0; j<count; ++j) {
            int id=unknown[j], width=constants[id].width();
            if (width>largest) { largest=width; which=id; }
        }
        Range last=auxiliary ? interval() : constants[n-1];
        int tests=which==-1 ? 99 : (first ? 12 : 10);
        for (int i=0; i<tests; ++i) {
            Row row=data[i];
            if (prefix && row.k*row.k+row.r>90) continue;
            if (!possible(row,sign,last)) return;
        }
        if (which<0) {
            std::cerr << "Possible expression, sign " << sign << "\n";
            for (int j=0; j<n; ++j)
                std::cerr << ops[j].op << ' ' << ops[j].a << ' ' << ops[j].b
                          << " parameter " << (!auxiliary && !paired && j==n-1 ? last.lo : constants[j].lo) << '\n';
            throw std::runtime_error("bound failed");
        }
        Range old=constants[which];
        int mid=old.lo+largest/2;
        constants[which].hi=mid;
        split(sign);
        constants[which]={mid+1,old.hi};
        split(sign);
        constants[which]=old;
    }

    bool single_use(int i) const {
        int p=ops[i].a;
        if (p<inputs) return false;
        for (int j=0; j<n; ++j)
            if (i!=j && (ops[j].a==p || ops[j].b==p)) return false;
        return true;
    }

    // Necessary conditions for computing either first digit from x with
    // at most five additional instructions. All exclusions are exact.
    bool first_possible() const {
        int uses[depth+1]={};
        int reciprocal=0, divisions=0, price=n;
        bool product=false;
        for (int i=0; i<n; ++i) {
            auto [op,a,b]=ops[i];
            ++uses[a];
            if (a!=b) ++uses[b];
            if (op=='r') { ++reciprocal; ++price; }
            if (op=='d' || op=='/' || op=='r') ++divisions;
            if (op=='*') product=true;
        }
        if (price>5 || divisions==0) return false;
        if (task!=Task::whole && task!=Task::tenth) return true;
        if (!product && divisions==1 && mask.find('R')==std::string::npos) {
            bool variable_divisor=false;
            for (int i=0; i<n; ++i) variable_divisor |= ops[i].op=='/';
            if (!variable_divisor) return false;
        }
        // A single path through trunc((x+c)/d) for d>=2 loses a required
        // transition. A unary chain with <=1 reciprocal has <=2 monotone pieces.
        if (uses[0]==1 && (ops[0].op=='d' ||
            (ops[0].op=='a' && uses[1]==1 && ops[1].op=='d'))) return false;
        if (task==Task::tenth && mask.find('B')==std::string::npos && reciprocal<=1) return false;
        if (task==Task::tenth && ops[n-1].op=='/' && ops[n-1].a==0) return false;
        return true;
    }

    // The two extra tests for independent last operations. All constants
    // in this prefix remain explicit, including the last one.
    void independent() {
        if (auxiliary && n==3 && ops[0].op=='a' &&
            (ops[1].op=='m' || ops[1].op=='d') && ops[2].op=='a') return; // envelopes
        count=0;
        for (int i=0; i<n; ++i) {
            char op=ops[i].op;
            if (op=='a' || op=='m' || op=='d' || op=='r') {
                if (auxiliary && single_use(i) && ops[ops[i].a-inputs].op==op && op!='r') return;
                constants[i]=op=='a' ? Range{-2*L,2*L} : op=='r' ? Range{1,L} : Range{2,L};
                if (op=='d' && ops[i].a==0) constants[i].hi=99;
                unknown[count++]=i;
            }
        }
        if (paired) {
            test_pairs();
            return;
        }
        for (End e : endings) {
            ending=e;
            for (int sign : {1,-1}) {
                ++forms;
                split(sign);
            }
        }
    }

    void exclude() {
        if (auxiliary || paired) { independent(); return; }
        if (first && !prefix && !first_possible()) return;
        if (ops[n-1].op=='*' && ops[n-1].a==ops[n-1].b) return;
        if (n>=2 && ops[n-1].op=='a' && ops[n-2].op=='m') return;
        count=0;
        bool affine=true;
        for (int i=0; i<n; ++i) {
            char op=ops[i].op;
            if (op=='*' || op=='/' || op=='d' || op=='r') affine=false;
            if (op=='a' || op=='m' || op=='d' || op=='r') {
                if (i==n-1 && op=='m') return; // y takes the value one
                if (single_use(i) && ops[ops[i].a-inputs].op==op && op!='r') return;
                constants[i]=op=='a' ? Range{-2*L,2*L} : op=='r' ? Range{1,L} : Range{2,L};
                if (first && op=='d' && ops[i].a==0) constants[i].hi=99;
                if (i!=n-1) unknown[count++]=i;
            }
        }
        if (affine) return; // for k=1 the three values 0,4,7 are not affine in r
        ++forms;
        split(1);
        split(-1);
    }

    void operators(int i) {
        if (i==n) { exclude(); return; }
        auto [op,a,b]=ops[i];
        if (mask[i]=='B') {
            ops[i].op='*';
            operators(i+1);
            if (a!=b) {
                for (char ch : std::string("+-/")) {
                    ops[i].op=ch;
                    operators(i+1);
                }
                ops[i]={'/',b,a};
                operators(i+1);
            }
        } else {
            for (char ch : (mask[i]=='R' ? std::string("r") : std::string("amd"))) {
                ops[i].op=ch;
                operators(i+1);
            }
        }
        ops[i]={op,a,b};
    }

    void parents(int i) {
        if (i==n) {
            int used=1<<(inputs+n-1);
            for (int j=n-1; j>=0; --j) {
                if (!(used & (1<<(inputs+j)))) return;
                used |= (1<<ops[j].a) | (1<<ops[j].b);
            }
            // Y varies with r for a fixed k, and with k for a fixed r.
            if ((used&1) && (first || (used&6))) operators(0);
            return;
        }
        for (int a=0; a<inputs+i; ++a) {
            for (int b=a; b<(mask[i]=='B' ? inputs+i : a+1); ++b) {
                // Independent adjacent nodes can be ordered by their parents.
                if (!paired && !auxiliary && i && b<inputs+i-1 &&
                    std::tie(b,a,mask[i]) < std::tie(ops[i-1].b,ops[i-1].a,mask[i-1])) continue;
                ops[i]={'?',a,b};
                parents(i+1);
            }
        }
    }

    void patterns(int budget) {
        bool relevant=first ? (mask.size()<=4 || mask.find('R')!=std::string::npos)
                            : (mask.find('B')!=std::string::npos && mask!="UUUB");
        if (auxiliary) relevant=mask.size()<=3;
        if (paired) relevant=mask.size()==3 && budget==0;
        if (!mask.empty() && relevant) {
            n=static_cast<int>(mask.size());
            parents(0);
        }
        for (char ch : std::string("BUR")) {
            int cost=ch=='R' ? 2 : 1;
            if (cost<=budget) {
                mask.push_back(ch);
                patterns(budget-cost);
                mask.pop_back();
            }
        }
    }
    void positive_control() {
        // Explicit witnesses just outside the excluded budgets. They test
        // the same range evaluator at singleton parameter intervals.
        if (task!=Task::whole && shift!=3) return;
        n=5;
        if (shift==3) {
            ops={{{'m',1,1},{'+',0,3},{'m',0,0},{'a',5,5},{'/',6,4}}};
            constants={{{13,13},{},{71,71},{-216,-216},{}}};
        } else {
            ops={{{'a',0,0},{'r',1,1},{'a',2,2},{'a',1,1},{'/',4,3}}};
            constants={{{3,3},{462,462},{24,24},{177,177},{}}};
        }
        Range last{};
        for (auto row : data)
            if (!possible(row,1,last)) throw std::runtime_error("positive control failed");
    }
public:
    explicit Search(Task t, int u=0, bool short_prefix=false) :
        task(t), shift(u), first(t!=Task::tail), prefix(short_prefix),
        auxiliary(t==Task::aux_k || t==Task::aux_y),
        paired(t==Task::pair_k || t==Task::pair_y),
        inputs(first ? 1 : 3), data(rows(first)) {}
    void run(const std::string& name) {
        positive_control();
        if (!first) separable_case(shift,data);
        if (auxiliary) {
            envelopes();
            n=0;
            independent(); // Q can be x itself
        }
        patterns(prefix ? 3 : auxiliary || !first ? 4 : 5);
        std::cout << name << " : ";
        if (!first) std::cout << "separable case excluded, ";
        if (auxiliary) std::cout << "envelopes excluded, ";
        std::cout << forms << " forms, " << boxes << " boxes, no solution" << std::endl;
    }
};
} // namespace

int main(int argc, char** argv) {
    std::string choice=argc==1 ? "" : argv[1];
    bool ran=false;
    if (choice.empty() || choice=="prefix") {
        Search(Task::whole,0,true).run("prefix 1..90, first k");
        Search(Task::tenth,0,true).run("prefix 1..90, first y");
        ran=true;
    }
    for (int h : {3,4,5,6}) {
        if (choice.empty() || choice==std::to_string(h)) {
            Search(Task::tail,h).run("shift "+std::to_string(h));
            ran=true;
        }
    }
    auto test=[&](std::string name, Task t) {
        if (choice.empty() || choice==name) { Search(t).run(name); ran=true; }
    };
    test("k",Task::whole);
    test("y",Task::tenth);
    test("sum",Task::sum);
    test("difference",Task::difference);
    test("scaled",Task::scaled);
    test("aux-k",Task::aux_k);
    test("aux-y",Task::aux_y);
    test("pair-k",Task::pair_k);
    test("pair-y",Task::pair_y);
    if (!ran) throw std::invalid_argument("unknown test, see docs/lower-bounds.md");
}
