function [S2,r,COST,Z,C,Sr,Ll,LP] = fit_ao(POP,Ir,x,y)
FJ=27;
x(1)=POP(FJ+1);y(1)=POP(FJ+2); 
a=zeros(FJ+1,FJ+1);
for i=1:1:FJ+1
    for j=1:1:FJ+1
        a(i,j)=sqrt((x(i)-x(j))^2+(y(i)-y(j))^2);
    end
end
b=linspace(2,FJ+1,FJ);
k1=zeros(FJ+1,FJ+1);
k1(1,:)=a(1,:);
S1=[];%集合1
r=zeros(2,FJ);
for i=1:FJ
u=reshape(k1,1,(FJ+1)^2);
u1=sort(u);
[I,J]=ind2sub(size(k1), find(k1==u1(((FJ+1)^2+1)-POP(i))));
r(1,i)=I(1);
r(2,i)=J(1);
k1(:,J(1))=0;
b(b==J(1))=[];
k1(J(1),b)=a(J(1),b);
S1=[S1,J(1)];
end
k1=zeros(FJ+1,FJ+1);
for i=1:length(r(1,:))
    k1(r(1,i),r(2,i))=1;
end
P=dgraf(k1); %P为可达矩阵
S2=[];%排序后的电缆型号
for i=1:FJ
    S2(S1(i)-1)=POP(i+FJ+2);%电缆后一点S1(i)-1
end
Z=0;
C1=980.99;
C2=1221.21;
C3=1491.48;
C4=1771.79;
C5=2302.33;
C6=2811.33;
C7=10^12;
z1=0.387/1000;%Ω/m
z2=0.193/1000;
z3=0.124/1000;
z4=0.0761/1000;
z5=0.0481/1000;
z6=0.0449/1000;
z7=0.044/1000;
h=8760;%hr
%e1=0.1;%E/KWh前10年
%e2=0.047;%KWh后15年
%e=e1*10+e2*15;
e=11.8;%yuan/kwh
for i=1:FJ
    L=[find(P(r(2,i),:)==1),r(2,i)];%连接的风机集合
    num=length(L);
    II(r(2,i))=0;
    for j=1:num
    II(r(2,i))=II(r(2,i))+Ir(L(j)-1);
    end
end
Sr=zeros(1,FJ+1);
for i=2:FJ+1
    if II(i)<=175
        Sr(i)=1;
    elseif II(i)<=255&&II(i)>175
        Sr(i)=2; 
    elseif II(i)<=335&&II(i)>255
        Sr(i)=3; 
    elseif II(i)<=430&&II(i)>335
        Sr(i)=4; 
    elseif II(i)<=550&&II(i)>430
        Sr(i)=5; 
    elseif II(i)<=630&&II(i)>550
        Sr(i)=6; 
    elseif II(i)>630
        Sr(i)=7; 
    end
end
for i=1:FJ %电缆后连接的风机序号
    if Sr(i+1)>S2(i)
        S2(i)=Sr(i+1);
    end
end
% S2=Sr;
for i=1:FJ
    if S2(r(2,i)-1)==1
    Z=Z+3*e*((II(r(2,i))^2)*z1*sqrt((x(r(1,i))-x(r(2,i)))^2+(y(r(1,i))-y(r(2,i)))^2))*h/1000;%E
    elseif S2(r(2,i)-1)==2
    Z=Z+3*e*((II(r(2,i))^2)*z2*sqrt((x(r(1,i))-x(r(2,i)))^2+(y(r(1,i))-y(r(2,i)))^2))*h/1000;
    elseif S2(r(2,i)-1)==3
    Z=Z+3*e*((II(r(2,i))^2)*z3*sqrt((x(r(1,i))-x(r(2,i)))^2+(y(r(1,i))-y(r(2,i)))^2))*h/1000;
    elseif S2(r(2,i)-1)==4
    Z=Z+3*e*((II(r(2,i))^2)*z4*sqrt((x(r(1,i))-x(r(2,i)))^2+(y(r(1,i))-y(r(2,i)))^2))*h/1000;
    elseif S2(r(2,i)-1)==5
    Z=Z+3*e*((II(r(2,i))^2)*z5*sqrt((x(r(1,i))-x(r(2,i)))^2+(y(r(1,i))-y(r(2,i)))^2))*h/1000;
    elseif S2(r(2,i)-1)==6
    Z=Z+3*e*((II(r(2,i))^2)*z6*sqrt((x(r(1,i))-x(r(2,i)))^2+(y(r(1,i))-y(r(2,i)))^2))*h/1000;
    elseif S2(r(2,i)-1)==7
    Z=Z+3*e*((II(r(2,i))^2)*z7*sqrt((x(r(1,i))-x(r(2,i)))^2+(y(r(1,i))-y(r(2,i)))^2))*h/1000;
    end
end
C=0;
for i=1:FJ
    if S2(r(2,i)-1)==1
    C=C+3*C1*sqrt((x(r(1,i))-x(r(2,i)))^2+(y(r(1,i))-y(r(2,i)))^2);%E
    elseif S2(r(2,i)-1)==2
    C=C+3*C2*sqrt((x(r(1,i))-x(r(2,i)))^2+(y(r(1,i))-y(r(2,i)))^2);
    elseif S2(r(2,i)-1)==3
    C=C+3*C3*sqrt((x(r(1,i))-x(r(2,i)))^2+(y(r(1,i))-y(r(2,i)))^2);
    elseif S2(r(2,i)-1)==4
    C=C+3*C4*sqrt((x(r(1,i))-x(r(2,i)))^2+(y(r(1,i))-y(r(2,i)))^2);
    elseif S2(r(2,i)-1)==5
    C=C+3*C5*sqrt((x(r(1,i))-x(r(2,i)))^2+(y(r(1,i))-y(r(2,i)))^2);
    elseif S2(r(2,i)-1)==6
    C=C+3*C6*sqrt((x(r(1,i))-x(r(2,i)))^2+(y(r(1,i))-y(r(2,i)))^2);
    elseif S2(r(2,i)-1)==7
    C=C+3*C7*sqrt((x(r(1,i))-x(r(2,i)))^2+(y(r(1,i))-y(r(2,i)))^2);
    end
end
PE=0;
for i=1:FJ
    for j=i+1:FJ
       ea11=x(r(1,i))-x(r(2,i));
       ea12=x(r(1,j))-x(r(2,j));
       ea21=y(r(1,i))-y(r(2,i));
       ea22=y(r(1,j))-y(r(2,j));
       eq1=x(r(1,j))-x(r(2,i));
       eq2=y(r(1,j))-y(r(2,i));
       EA=[ea11 ea12;ea21 ea22];
       ED=[(ea22*eq1-ea12*eq2);(-ea21*eq1+ea11*eq2)];
       EB=((det(EA))^(-1))*ED;
       if det(EA)==0
           if x(r(1,i))==x(r(2,i))&&x(r(1,i))==x(r(2,j))
               if (max(y(r(1,i)),y(r(2,i)))-min(y(r(1,j)),y(r(2,j))))*(min(y(r(1,i)),y(r(2,i)))-max(y(r(1,j)),y(r(2,j))))<0
                   PE=PE+1;
               end
           elseif ((x(r(1,i))-x(r(2,i)))/(y(r(1,i))-y(r(2,i))))==((x(r(1,i))-x(r(2,j)))/(y(r(1,i))-y(r(2,j))))
               if (max(x(r(1,i)),x(r(2,i)))-min(x(r(1,j)),x(r(2,j))))*(min(x(r(1,i)),x(r(2,i)))-max(x(r(1,j)),x(r(2,j))))<0
                   PE=PE+1;
               end
           end
       elseif (EB(1)>0&&EB(1)<1&&EB(2)>0&&EB(2)<1)
           PE=PE+1;
       elseif ((EB(1)==0||EB(1)==1)&&EB(2)>0&&EB(2)<1)||((EB(2)==0||EB(2)==1)&&EB(1)>0&&EB(1)<1)
           if r(2,i)~=r(1,j)&&r(1,i)~=r(1,j)
               PE=PE+1;
           end
       end
    end
end
PE1=PE*(10)^15;
% if PE == 0 || isempty(PE) || isempty(C)
%     PE1 = 0;  % 若无交叉或数据无效，不惩罚
% else
%     PE1 = PE * (mean(C) / mean(PE));
% end

Ll=0;
% for i=1:1:FJ
%         Ll=Ll+sqrt((x(r(1,i))-x(r(2,i)))^2+(y(r(1,i))-y(r(1,i)))^2);
% end
for i = 1:FJ  
    dx = x(r(1,i)) - x(r(2,i));  % x 距离分量
    dy = y(r(1,i)) - y(r(2,i));  % y 距离分量
    Ll = Ll + sqrt(dx^2 + dy^2); % 两点间距离（欧几里得距离）
end
LP=Ll*13.7816;
COST=Z+C+PE1+LP;