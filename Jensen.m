function V= Jensen(R1,R2,r1,S,Vo,VCpCt)
Vo=round(Vo);
i=(find(VCpCt(:,1)==Vo));
Ct=VCpCt(i,3);
V=Vo-Vo*(1-sqrt(1-Ct))*((R1/r1)^2)*(S/(pi*R2^2));


