// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Linq.Expressions;
using System.Reflection;
using System.Runtime.ExceptionServices;

namespace TensorSharp
{
    [AttributeUsage(AttributeTargets.Class)]
    public class OpsClassAttribute : Attribute
    {
    }

    [AttributeUsage(AttributeTargets.Method)]
    public abstract class RegisterOp : Attribute
    {
        public string OpName { get; private set; }

        public RegisterOp(string opName)
        {
            OpName = opName;
        }

        protected static object? InvokeRegisteredMethod(object instance, MethodInfo method, object?[] args)
        {
            try
            {
                // MethodInfo.Invoke costs ~10-20 us per call (argument boxing +
                // runtime binding), which dominates small-op workloads such as
                // token-by-token decode. Compile each registered method into a
                // strongly-typed delegate once and call that instead.
                var compiled = CompiledHandlers.GetOrAdd(method, CompileHandler);
                return compiled(instance, args);
            }
            catch (TargetInvocationException ex) when (ex.InnerException != null)
            {
                ExceptionDispatchInfo.Capture(ex.InnerException).Throw();
                throw;
            }
        }

        private static readonly ConcurrentDictionary<MethodInfo, Func<object?, object?[], object?>> CompiledHandlers
            = new();

        private static Func<object?, object?[], object?> CompileHandler(MethodInfo method)
        {
            var instParam = Expression.Parameter(typeof(object), "inst");
            var argsParam = Expression.Parameter(typeof(object?[]), "args");
            var parameters = method.GetParameters();
            var converted = new Expression[parameters.Length];
            for (int i = 0; i < parameters.Length; i++)
                converted[i] = Expression.Convert(
                    Expression.ArrayIndex(argsParam, Expression.Constant(i)),
                    parameters[i].ParameterType);
            Expression call = method.IsStatic
                ? Expression.Call(method, converted)
                : Expression.Call(Expression.Convert(instParam, method.DeclaringType!), method, converted);
            Expression body = method.ReturnType == typeof(void)
                ? Expression.Block(call, Expression.Constant(null, typeof(object)))
                : Expression.Convert(call, typeof(object));
            return Expression.Lambda<Func<object?, object?[], object?>>(body, instParam, argsParam).Compile();
        }

        public abstract void DoRegister(object instance, MethodInfo method, IEnumerable<OpConstraint> paramConstraints);
    }

    [AttributeUsage(AttributeTargets.Method)]
    public class RegisterOpStorageType : RegisterOp
    {
        private readonly Type storageType;

        public RegisterOpStorageType(string opName, Type storageType) : base(opName)
        {
            this.storageType = storageType;
        }

        public override void DoRegister(object instance, MethodInfo method, IEnumerable<OpConstraint> paramConstraints)
        {
            List<OpConstraint> constraints = new List<OpConstraint>();
            constraints.AddRange(paramConstraints);
            constraints.Add(new ArgCountConstraint(method.GetParameters().Length));

            ParameterInfo[] methodParams = method.GetParameters();
            for (int i = 0; i < methodParams.Length; ++i)
            {
                if (methodParams[i].ParameterType == typeof(Tensor))
                {
                    constraints.Add(new ArgStorageTypeConstraint(i, storageType));
                }
            }

            OpRegistry.Register(OpName, args => InvokeRegisteredMethod(instance, method, args), constraints);
        }
    }




    [AttributeUsage(AttributeTargets.Parameter)]
    public abstract class ArgConstraintAttribute : Attribute
    {
        public ArgConstraintAttribute()
        {
        }

        public abstract IEnumerable<OpConstraint> GetConstraints(ParameterInfo parameter, object instance);
    }

}
